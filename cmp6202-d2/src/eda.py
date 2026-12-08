"""Exploratory data analysis (Section 2). Statistics are computed on the TRAINING
split only, so no modelling decision is informed by the hold-out test set. The
leakage check (E5) loads `duration` separately and also uses training rows only.

EDA questions
  E1 Is the data complete and consistent? Are there disguised missing values or sentinels?
  E2 How imbalanced is the target, and what does that imply for metrics?
  E3 How are numeric features distributed (skew, outliers), and are outliers errors?
  E4 Which features are associated with subscription, and how strongly?
  E5 Does any feature leak the outcome?
"""
import numpy as np
import pandas as pd
from scipy import stats

from .config import CATEGORICAL, CLASS_COLORS, NUMERIC, PALETTE, TAB, UNKNOWN_COLS
from .data import cramers_v, integrity_report, iqr_outlier_counts
from .plotting import plt, save, style

MONTHS = ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"]


def _rate_bar(ax, df, col, y, order=None, min_n=0):
    g = df.assign(y=y.values).groupby(col)["y"].agg(["mean", "size"])
    g = g[g["size"] >= min_n]
    g = g.loc[[o for o in order if o in g.index]] if order else g.sort_values("mean")
    ax.barh([str(i) for i in g.index], g["mean"] * 100, color=PALETTE[0], height=0.65)
    for i, (m, n) in enumerate(zip(g["mean"], g["size"])):
        ax.text(m * 100 + 0.8, i, f"{m:.0%} (n={n})", va="center", fontsize=7, color="#444444")
    ax.axvline(y.mean() * 100, color="#999999", linestyle="--", linewidth=1)
    ax.set_xlim(0, max(g["mean"].max() * 100 * 1.45, 20))
    ax.tick_params(axis="y", labelsize=7.5)
    ax.set_title(col, fontsize=9)


def run_eda(X_tr, y_tr, X_full, y_full, Xd_tr) -> dict:
    """Xd_tr = training rows including `duration` (for the leakage question E5 only)."""
    style()
    res = {"integrity_full": integrity_report(X_full, y_full),
           "integrity_train": integrity_report(X_tr, y_tr)}

    counts = y_full.value_counts().rename({0: "no", 1: "yes"})
    fig, ax = plt.subplots(figsize=(4.2, 3))
    bars = ax.bar(counts.index, counts.values, color=[CLASS_COLORS[k] for k in counts.index], width=0.55)
    for b, v in zip(bars, counts.values):
        ax.text(b.get_x() + b.get_width() / 2, v + 40, f"{v:,} ({v/len(y_full):.1%})", ha="center", fontsize=9)
    ax.set_ylabel("Clients"); ax.set_xlabel("Subscribed to term deposit")
    ax.set_title(f"Class balance (full dataset, n={len(y_full):,})"); ax.set_ylim(0, counts.max() * 1.15)
    save(fig, "01_class_balance")

    rows = []
    for c in UNKNOWN_COLS + ["poutcome"]:
        m = X_tr[c] == "unknown"
        rows.append({"column": c, "unknown_n": int(m.sum()), "unknown_pct": m.mean() * 100,
                     "rate_if_unknown": y_tr[m].mean() * 100, "rate_if_known": y_tr[~m].mean() * 100})
    m = X_tr["pdays"] == -1
    rows.append({"column": "pdays (= -1)", "unknown_n": int(m.sum()), "unknown_pct": m.mean() * 100,
                 "rate_if_unknown": y_tr[m].mean() * 100, "rate_if_known": y_tr[~m].mean() * 100})
    miss = pd.DataFrame(rows)
    miss.round(2).to_csv(TAB / "eda_missing_audit.csv", index=False)
    res["missing_audit"] = miss.round(2).to_dict(orient="records")

    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.2), sharey=True)
    yl = miss["column"].tolist()
    axes[0].barh(yl, miss["unknown_pct"], color=PALETTE[1], height=0.6)
    for i, (p, n) in enumerate(zip(miss["unknown_pct"], miss["unknown_n"])):
        axes[0].text(p + 1, i, f"{p:.1f}% ({n:,})", va="center", fontsize=8)
    axes[0].set(xlabel="% of training rows", title="Share of 'unknown' / sentinel values", xlim=(0, 105))
    yy = np.arange(len(yl))
    axes[1].hlines(yy, miss["rate_if_known"], miss["rate_if_unknown"], color="#bbbbbb", linewidth=2)
    axes[1].scatter(miss["rate_if_known"], yy, color=PALETTE[0], s=40, zorder=3, label="value known")
    axes[1].scatter(miss["rate_if_unknown"], yy, color=PALETTE[1], s=40, zorder=3, label="unknown / sentinel")
    axes[1].set(xlabel="Subscription rate (%)", title="Subscription rate: known vs unknown")
    axes[1].legend(fontsize=8, loc="lower right"); axes[0].invert_yaxis()
    save(fig, "02_missing_audit")

    # contact 'unknown' by month: systematic, not random
    ct = pd.crosstab(X_tr["month"], X_tr["contact"] == "unknown").reindex(MONTHS).fillna(0)
    fig, ax = plt.subplots(figsize=(7, 3))
    ax.bar(MONTHS, ct[False], color=PALETTE[0], label="contact recorded", width=0.7)
    ax.bar(MONTHS, ct[True], bottom=ct[False], color=PALETTE[1], label="contact 'unknown'", width=0.7,
           edgecolor="white", linewidth=1)
    ax.set(ylabel="Training rows", title="'contact = unknown' is concentrated in May-June")
    ax.legend(fontsize=8)
    save(fig, "03_contact_unknown_by_month")
    res["contact_unknown_may_jun_share_train"] = float(ct.loc[["may", "jun"], True].sum() / ct[True].sum())

    num = X_tr[NUMERIC]
    desc = num.describe().T
    desc["skew"] = num.skew()
    desc["skew_excl_sentinel"] = desc["skew"]
    desc.loc["pdays", "skew_excl_sentinel"] = num.loc[num.pdays != -1, "pdays"].skew()
    desc["iqr_outliers"] = iqr_outlier_counts(num)
    desc.round(3).to_csv(TAB / "eda_summary_statistics.csv")
    res["skew"] = desc["skew"].round(2).to_dict()
    res["iqr_outliers"] = desc["iqr_outliers"].to_dict()
    res["negative_balance_train"] = int((X_tr.balance < 0).sum())
    hi_bal = X_tr.balance > X_tr.balance.quantile(.75) + 1.5 * (X_tr.balance.quantile(.75) - X_tr.balance.quantile(.25))
    res["balance_outlier_rate"] = [int(hi_bal.sum()), float(y_tr[hi_bal].mean()), float(y_tr[~hi_bal].mean())]
    hi_camp = X_tr.campaign > 10
    res["campaign_gt10"] = [int(hi_camp.sum()), float(y_tr[hi_camp].mean())]

    fig, axes = plt.subplots(2, 3, figsize=(11, 5.4))
    specs = [("age", None), ("balance", "symlog"), ("day", None), ("campaign", "log"),
             ("pdays", "nonsentinel"), ("previous", "log")]
    for ax, (f, mode) in zip(axes.ravel(), specs):
        d = X_tr[f]; mask = np.ones(len(d), bool)
        if mode == "nonsentinel":
            mask = (d != -1).values
        lo, hi = d[mask].min(), d[mask].max()
        bins = np.geomspace(max(lo, 1), hi + 1, 25) if mode == "log" else 25
        if mode == "symlog":   # bins equally spaced on the symlog scale the axis uses
            t = lambda v: np.sign(v) * np.log10(1 + np.abs(v) / 100)
            ti = lambda u: np.sign(u) * 100 * (10 ** np.abs(u) - 1)
            bins = ti(np.linspace(t(lo), t(hi), 30))
        for cls, name in [(0, "no"), (1, "yes")]:
            v = d[mask & (y_tr == cls).values]
            if mode == "log": v = v[v > 0]
            ax.hist(v, bins=bins, alpha=0.6, color=CLASS_COLORS[name], label=name, density=True,
                    edgecolor="white", linewidth=0.5)
        if mode in ("log",): ax.set_xscale("log")
        if mode == "symlog": ax.set_xscale("symlog", linthresh=100)
        t = f + (" (excl. -1 sentinel)" if mode == "nonsentinel" else "") + (" (>0, log x)" if mode == "log" else "")
        ax.set_title(f"{t}  skew {desc.loc[f, 'skew']:.1f}", fontsize=8.5)
        ax.tick_params(labelsize=7); ax.set_yticks([])
    axes[0, 0].legend(fontsize=8, title="subscribed", title_fontsize=8)
    fig.suptitle("Numeric features by class (training set, density)", fontweight="bold")
    fig.tight_layout()
    save(fig, "04_numeric_distributions")

    rows = []
    for f in NUMERIC:
        a, b = X_tr.loc[y_tr == 1, f], X_tr.loc[y_tr == 0, f]
        u, p = stats.mannwhitneyu(a, b, alternative="two-sided")
        rows.append({"feature": f, "type": "numeric", "test": "Mann-Whitney U",
                     "effect": 2 * u / (len(a) * len(b)) - 1, "effect_name": "rank-biserial", "p_value": p})
    for f in CATEGORICAL:
        t = pd.crosstab(X_tr[f], y_tr)
        chi2, p, *_ = stats.chi2_contingency(t, correction=False)
        rows.append({"feature": f, "type": "categorical", "test": "chi-square",
                     "effect": cramers_v(X_tr[f], y_tr), "effect_name": "Cramer's V", "p_value": p})
    assoc = pd.DataFrame(rows)
    assoc["p_bonferroni"] = np.minimum(assoc["p_value"] * len(assoc), 1.0)
    assoc = assoc.sort_values("effect", key=np.abs, ascending=False)
    assoc.to_csv(TAB / "eda_associations.csv", index=False)
    res["associations"] = assoc[["feature", "effect_name", "effect", "p_bonferroni"]].round(4).values.tolist()

    fig, axes = plt.subplots(2, 2, figsize=(11, 6.4))
    _rate_bar(axes[0, 0], X_tr, "poutcome", y_tr)
    _rate_bar(axes[0, 1], X_tr, "month", y_tr, order=MONTHS[::-1])
    _rate_bar(axes[1, 0], X_tr, "contact", y_tr)
    _rate_bar(axes[1, 1], X_tr, "job", y_tr)
    for ax in axes[1]: ax.set_xlabel("Subscription rate (%)  - dashed = overall")
    fig.suptitle("Subscription rate by category (training set)", fontweight="bold")
    fig.tight_layout()
    save(fig, "05_rate_by_category")
    pos = X_tr.assign(y=y_tr.values)
    res["rate_poutcome"] = pos.groupby("poutcome")["y"].mean().round(3).to_dict()
    res["rate_month"] = pos.groupby("month")["y"].agg(["mean", "size"]).round(3).to_dict(orient="index")

    # numeric redundancy (Spearman, robust to skew)
    corr = X_tr[NUMERIC].corr(method="spearman")
    upper = corr.where(np.triu(np.ones(corr.shape), 1).astype(bool)).abs().stack()
    res["max_spearman_pair"] = [list(upper.idxmax()), float(upper.max())]
    corr.round(3).to_csv(TAB / "eda_spearman.csv")
    res["cramers_v_month_contact"] = cramers_v(X_tr["month"], X_tr["contact"])
    res["cramers_v_poutcome_pdays_sentinel"] = cramers_v(X_tr["poutcome"], X_tr["pdays"] == -1)

    d = Xd_tr["duration"]
    dec = pd.qcut(d, 10)
    rate = y_tr.groupby(dec, observed=True).mean()
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    labels = [f"{int(iv.left)}-{int(iv.right)}" for iv in rate.index]
    ax.bar(labels, rate.values * 100, color=PALETTE[1], width=0.7)
    ax.axhline(y_tr.mean() * 100, color="#999999", linestyle="--", linewidth=1)
    ax.set(xlabel="Call duration decile (seconds)", ylabel="Subscription rate (%)",
           title="Call duration predicts the outcome but is only known after the call")
    ax.tick_params(axis="x", rotation=35, labelsize=7.5)
    save(fig, "06_duration_leakage")
    u, p = stats.mannwhitneyu(d[y_tr == 1], d[y_tr == 0])
    res["duration_rank_biserial"] = float(2 * u / ((y_tr == 1).sum() * (y_tr == 0).sum()) - 1)
    res["duration_rate_lowest_highest_decile"] = [float(rate.iloc[0]), float(rate.iloc[-1])]
    res["duration_zero_or_tiny_lt10s_rate"] = float(y_tr[d < 10].mean()) if (d < 10).any() else None
    return res
