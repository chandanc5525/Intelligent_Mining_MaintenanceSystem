"""
Reusable EDA helpers: interim tables (data/interim) and README charts (docs/images).

Works for binary classification and regression targets.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

NAVY, TEAL, CORAL, GREY = "#0b2545", "#13a89e", "#e4572e", "#8d99ae"
plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 130, "axes.spines.top": False, "axes.spines.right": False,
    "axes.titleweight": "bold", "axes.titlesize": 12, "axes.labelsize": 10, "font.size": 10,
    "axes.grid": True, "grid.alpha": 0.25,
})


def _save(fig, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def feature_statistics(df, target, features, task):
    rows = []
    for f in features:
        x = df[f]
        r = dict(feature=f, mean=x.mean(), std=x.std(), min=x.min(), p25=x.quantile(.25),
                 median=x.median(), p75=x.quantile(.75), max=x.max())
        if task == "classification":
            a, b = x[df[target] == 0], x[df[target] == 1]
            pooled = np.sqrt((a.var() + b.var()) / 2) or 1
            r.update(mean_negative=a.mean(), mean_positive=b.mean(), cohens_d=(b.mean() - a.mean()) / pooled,
                     mw_p=stats.mannwhitneyu(a, b).pvalue)
        else:
            r.update(pearson_target=x.corr(df[target]))
        r["spearman_target"] = x.corr(df[target], method="spearman")
        rows.append(r)
    out = pd.DataFrame(rows)
    key = "cohens_d" if task == "classification" else "spearman_target"
    return out.reindex(out[key].abs().sort_values(ascending=False).index).reset_index(drop=True)


def group_table(df, target, group, task):
    g = df.groupby(group)[target]
    if task == "classification":
        t = pd.DataFrame({"n": g.size(), "positives": g.sum(), "rate": g.mean()})
    else:
        t = pd.DataFrame({"n": g.size(), "mean_target": g.mean(), "std_target": g.std()})
    return t.round(5)


def decile_table(df, feature, target):
    q = pd.qcut(df[feature], 10, duplicates="drop")
    t = df.groupby(q, observed=True)[target].agg(["mean", "count"]).reset_index()
    t["bin"] = t[feature].astype(str)
    t["mid"] = t[feature].apply(lambda i: i.mid).astype(float)
    return t[["bin", "mid", "mean", "count"]].rename(columns={"mean": "target_mean"})


# ---------------------------------------------------------------- charts
def plot_target(df, target, task, path, labels=("Negative", "Positive")):
    fig, ax = plt.subplots(figsize=(8, 3.6))
    if task == "classification":
        c = df[target].value_counts().sort_index()
        bars = ax.bar([labels[0], labels[1]], c.values, color=[TEAL, CORAL], width=0.55)
        for b, v in zip(bars, c.values):
            ax.text(b.get_x() + b.get_width() / 2, v, f"{v:,}\n({v / c.sum():.1%})", ha="center", va="bottom")
        ax.set_ylabel("Records"); ax.set_title(f"Target balance: {target}")
        ax.set_ylim(0, c.max() * 1.22)
    else:
        ax.hist(df[target], bins=60, color=TEAL, edgecolor="white")
        ax.axvline(df[target].mean(), color=CORAL, lw=2, label=f"mean = {df[target].mean():.2f}")
        ax.set_xlabel(target); ax.set_ylabel("Records"); ax.legend(frameon=False)
        ax.set_title(f"Target distribution: {target}")
    _save(fig, path)


def plot_groups(df, target, groups, task, path):
    fig, axes = plt.subplots(1, len(groups), figsize=(5.5 * len(groups), 3.8))
    axes = np.atleast_1d(axes)
    for ax, g in zip(axes, groups):
        overall = df[target].mean()
        if task == "classification":
            t = df.groupby(g)[target].mean().sort_values()
            ax.barh(t.index.astype(str), t.values, color=NAVY)
            ax.set_xlabel("positive rate")
            ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
            ax.set_title(f"Positive rate by {g}")
        else:
            a = df.groupby(g)[target].agg(["mean", "std", "size"]).sort_values("mean")
            ci = 1.96 * a["std"] / np.sqrt(a["size"])
            ax.errorbar(a["mean"], a.index.astype(str), xerr=ci, fmt="o", color=NAVY, ecolor=GREY, capsize=4, ms=7)
            ax.set_xlabel(f"mean {target} (95% CI)")
            ax.set_title(f"Mean {target} by {g}")
        ax.axvline(overall, color=CORAL, ls="--", lw=1.5, label=f"overall {overall:.3g}")
        ax.legend(frameon=False, loc="lower right")
    _save(fig, path)


def plot_features(df, target, features, task, path, labels=("Negative", "Positive")):
    n = len(features)
    cols = 3
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(14, 3.4 * rows))
    axes = np.array(axes).reshape(-1)
    for ax, f in zip(axes, features):
        if task == "classification":
            lo, hi = df[f].quantile([0.005, 0.995])
            bins = np.linspace(lo, hi, 45)
            for v, col, lab in [(0, TEAL, labels[0]), (1, CORAL, labels[1])]:
                ax.hist(df.loc[df[target] == v, f].clip(lo, hi), bins=bins, density=True, alpha=0.55, color=col, label=lab)
            ax.legend(frameon=False, fontsize=8)
        else:
            s = df.sample(min(len(df), 6000), random_state=0)
            ax.hexbin(s[f], s[target], gridsize=35, cmap="GnBu", mincnt=1)
        ax.set_title(f); ax.set_xlabel("")
    for ax in axes[n:]:
        ax.set_visible(False)
    _save(fig, path)


def plot_correlation(stats_df, path, title="Spearman correlation with target"):
    t = stats_df.set_index("feature")["spearman_target"].sort_values()
    fig, ax = plt.subplots(figsize=(8, max(3, 0.32 * len(t))))
    ax.barh(t.index, t.values, color=[CORAL if v > 0 else TEAL for v in t.values])
    ax.axvline(0, color="black", lw=0.8)
    ax.set_title(title); ax.set_xlabel("Spearman rho")
    _save(fig, path)
