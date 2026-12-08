"""Model development and evaluation (Sections 3 and 4).

Protocol
 1. GridSearchCV with RepeatedStratifiedKFold (5x3) on the training set only.
    Hyperparameters are selected on average precision (PR-AUC), which, unlike
    ROC-AUC, is sensitive to performance on the rare positive class.
 2. Data-issue ablation (RQ3): the tuned LR and HGB pipelines are re-run with each
    data fix switched off, on identical folds, compared with a corrected t-test.
 3. Nested CV (outer 5x2, inner 5-fold grid search) gives an unbiased estimate
    of each tuning procedure, used for model selection and a Nadeau-Bengio test.
 4. Operating point: the bank can call 20% of clients, so the decision threshold
    is the 80th percentile of out-of-fold TRAINING scores (budget threshold).
 5. The locked test set is used once per final model.
"""
import json
import time

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import clone
from sklearn.calibration import calibration_curve
from sklearn.inspection import permutation_importance
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss,
                             confusion_matrix, f1_score, make_scorer, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import (GridSearchCV, RepeatedStratifiedKFold, StratifiedKFold,
                                     cross_val_predict, cross_validate, learning_curve)

from .config import (CONTACT_BUDGET, CV_FOLDS, CV_REPEATS, OUTER_FOLDS, PALETTE, SEED, TAB,
                     UNKNOWN_COLS)
from .models import get_models
from .preprocessing import make_preprocessor
from .plotting import plt, save, style


def capture_at(y, score, frac=CONTACT_BUDGET):
    """Share of all subscribers found by calling the top `frac` of clients by score."""
    y = np.asarray(y); k = int(np.ceil(frac * len(y)))
    top = np.argsort(-np.asarray(score), kind="stable")[:k]
    return y[top].sum() / y.sum()


def _capture_scorer(est, X, y):
    return capture_at(y, est.predict_proba(X)[:, 1])


SCORING = {"ap": "average_precision", "roc_auc": "roc_auc", "capture20": _capture_scorer,
           "brier": "neg_brier_score"}
SHORT = {"Logistic Regression": "LR", "k-Nearest Neighbours": "k-NN", "Decision Tree": "Tree",
         "Random Forest": "RF", "Gradient Boosting (HGB)": "HGB", "Dummy (prior)": "Dummy"}


def metrics_at(y, proba, thr=0.5) -> dict:
    y = np.asarray(y); pred = (proba >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    return {"threshold": thr, "flagged_pct": pred.mean(), "accuracy": accuracy_score(y, pred),
            "precision": precision_score(y, pred, zero_division=0), "recall": recall_score(y, pred),
            "specificity": tn / (tn + fp), "f1": f1_score(y, pred, zero_division=0),
            "ap": average_precision_score(y, proba), "roc_auc": roc_auc_score(y, proba),
            "capture20": capture_at(y, proba), "lift20": capture_at(y, proba) / CONTACT_BUDGET,
            "brier": brier_score_loss(y, proba), "TP": tp, "FP": fp, "FN": fn, "TN": tn}


def budget_threshold(est, X_tr, y_tr, frac=CONTACT_BUDGET):
    """Threshold that flags `frac` of clients, from out-of-fold training predictions."""
    oof = cross_val_predict(clone(est), X_tr, y_tr, method="predict_proba",
                            cv=StratifiedKFold(5, shuffle=True, random_state=SEED))[:, 1]
    return float(np.quantile(oof, 1 - frac)), oof


def _params_repr(p):
    out = {}
    for k, v in p.items():
        if hasattr(v, "fit"):
            v = "YeoJohnson" if "Power" in type(v).__name__ else type(v).__name__
        out[k.split("__")[-1]] = v
    return out


def tune_all(X_tr, y_tr):
    """Step 1: grid search every candidate; return fitted searches + CV table."""
    cv = RepeatedStratifiedKFold(n_splits=CV_FOLDS, n_repeats=CV_REPEATS, random_state=SEED)
    searches, rows = {}, []
    for name, (pipe, grid) in get_models().items():
        t0 = time.time()
        gs = GridSearchCV(pipe, grid or [{}], scoring=SCORING, refit="ap", cv=cv, n_jobs=-1)
        gs.fit(X_tr, y_tr)
        searches[name] = gs
        i = gs.best_index_
        r = {"model": name, "n_configs": len(gs.cv_results_["params"]), "fit_seconds": round(time.time() - t0, 1)}
        for m in SCORING:
            sign = -1 if m == "brier" else 1
            r[f"cv_{m}"] = sign * gs.cv_results_[f"mean_test_{m}"][i]
            r[f"cv_{m}_sd"] = gs.cv_results_[f"std_test_{m}"][i]
        r["best_params"] = _params_repr(gs.best_params_)
        rows.append(r)
        print(f"  tuned {name:26s} AP={r['cv_ap']:.4f} AUC={r['cv_roc_auc']:.4f} ({r['fit_seconds']}s)", flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(TAB / "cv_tuning_results.csv", index=False)
    return searches, table


def lr_grid_summary(searches):
    """Best CV AP achieved under each preprocessing option of the LR grid."""
    res = pd.DataFrame(searches["Logistic Regression"].cv_results_)
    res["power"] = res["param_prep__num__power"].map(lambda v: "yeo-johnson" if hasattr(v, "fit") else "none")
    res["scaler"] = res["param_prep__num__scale"].map(lambda v: type(v).__name__)
    for col in ["param_clf__class_weight", "param_clf__l1_ratio", "param_clean__unknown"]:
        res[col] = res[col].astype(object).where(res[col].notna(), "None").astype(str)
    out = {c: res.groupby(c)["mean_test_ap"].max().round(4).to_dict()
           for c in ["param_clean__unknown", "power", "scaler", "param_clf__l1_ratio", "param_clf__class_weight"]}
    with open(TAB / "lr_grid_summary.json", "w") as f:
        json.dump(out, f, indent=2)
    return out


#  RQ3 ablation
def _variant(best, Xd, **changes):
    """Clone a tuned pipeline and switch one data fix off (or the leak on)."""
    m = clone(best)
    p = m.get_params()
    if changes.pop("add_duration", False):
        scale = p["prep__num__scale"]
        m.set_params(prep=make_preprocessor(scale=not isinstance(scale, str), extra_numeric=["duration"]))
        m.set_params(prep__num__power=clone(p["prep__num__power"]) if hasattr(p["prep__num__power"], "fit") else "passthrough",
                     prep__num__scale=clone(scale) if hasattr(scale, "fit") else "passthrough")
    m.set_params(**changes)
    return m


def corrected_ttest(a, b, n_train, n_test):
    """Nadeau & Bengio (2003) corrected resampled t-test for repeated CV scores."""
    d = np.asarray(a) - np.asarray(b)
    k = len(d); var = d.var(ddof=1)
    t = d.mean() / np.sqrt((1 / k + n_test / n_train) * var) if var > 0 else 0.0
    return float(d.mean()), float(t), float(2 * stats.t.sf(abs(t), df=k - 1))


def cv_scores(est, X, y, drop_unknown_rows=False):
    """5x3 repeated stratified CV with fold-level AP / ROC-AUC / capture@20%.
    drop_unknown_rows removes rows with any 'unknown' from the TRAINING fold only
    (listwise deletion); validation folds are always complete, so scores stay comparable."""
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=SEED)
    out = {"ap": [], "roc_auc": [], "capture20": []}
    n_train_rows = []
    for tr, va in cv.split(X, y):
        Xa, ya = X.iloc[tr], y.iloc[tr]
        if drop_unknown_rows:
            keep = ~(Xa[UNKNOWN_COLS] == "unknown").any(axis=1)
            Xa, ya = Xa[keep], ya[keep]
        n_train_rows.append(len(Xa))
        p = clone(est).fit(Xa, ya).predict_proba(X.iloc[va])[:, 1]
        out["ap"].append(average_precision_score(y.iloc[va], p))
        out["roc_auc"].append(roc_auc_score(y.iloc[va], p))
        out["capture20"].append(capture_at(y.iloc[va], p))
    return {k: np.array(v) for k, v in out.items()}, int(np.mean(n_train_rows))


def data_issue_ablation(searches, X_tr, y_tr, Xd_tr):
    rows, fold_scores = [], {}
    n_tr = int(len(X_tr) * 0.8); n_te = len(X_tr) - n_tr
    for model in ["Logistic Regression", "Gradient Boosting (HGB)"]:
        best = searches[model].best_estimator_
        bp = best.get_params()
        lin = model == "Logistic Regression"
        variants = [
            ("Chosen pipeline (all fixes)", best, X_tr, False),
            ("Leaky: + call duration", _variant(best, Xd_tr, add_duration=True), Xd_tr, False),
            ("Sentinels not fixed (pdays -1, poutcome)", _variant(best, Xd_tr, clean__fix_sentinels=False), X_tr, False),
            ("'unknown' as category" if bp["clean__unknown"] == "impute" else "'unknown' imputed + indicator",
             _variant(best, Xd_tr, clean__unknown="category" if bp["clean__unknown"] == "impute" else "impute"), X_tr, False),
            ("Listwise deletion of 'unknown' rows", best, X_tr, True),
        ]
        if lin:
            yj_on = hasattr(bp["prep__num__power"], "fit")
            from .preprocessing import YEO_JOHNSON
            variants.append(("Yeo-Johnson " + ("off" if yj_on else "on"),
                             _variant(best, Xd_tr, prep__num__power="passthrough" if yj_on else clone(YEO_JOHNSON)),
                             X_tr, False))
        base = None
        for label, est, X, drop in variants:
            Xuse = Xd_tr if X is Xd_tr else X_tr
            s, ntr = cv_scores(est, Xuse, y_tr, drop_unknown_rows=drop)
            if base is None:
                base = s
            d, t, p = corrected_ttest(s["ap"], base["ap"], n_tr, n_te)
            rows.append({"model": SHORT[model], "variant": label, "train_rows_per_fold": ntr,
                         "cv_ap": s["ap"].mean(), "cv_ap_sd": s["ap"].std(ddof=1),
                         "cv_roc_auc": s["roc_auc"].mean(), "cv_capture20": s["capture20"].mean(),
                         "ap_diff_vs_chosen": d, "p_corrected": p if label != variants[0][0] else np.nan})
            fold_scores[(SHORT[model], label)] = s["ap"]
            print(f"  ablation {SHORT[model]:4s} {label:45s} AP={s['ap'].mean():.4f} p={p:.3f}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(TAB / "data_issue_ablation.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(11.5, 3.6), sharey=False)
    for ax, m in zip(axes, ["LR", "HGB"]):
        sub = df[df.model == m].iloc[::-1]
        yy = np.arange(len(sub))
        half = 1.96 * sub["cv_ap_sd"] / np.sqrt(15)
        cols = [PALETTE[1] if "Leaky" in v else (PALETTE[2] if "Chosen" in v else PALETTE[0]) for v in sub["variant"]]
        ax.errorbar(sub["cv_ap"], yy, xerr=half, fmt="none", ecolor="#999999", elinewidth=1.2, capsize=3)
        ax.scatter(sub["cv_ap"], yy, c=cols, s=55, zorder=3)
        ax.set_yticks(yy, sub["variant"], fontsize=7.5)
        ax.axvline(sub[sub.variant.str.startswith("Chosen")]["cv_ap"].iloc[0], color=PALETTE[2], ls="--", lw=1)
        ax.set(xlabel="CV average precision (5x3; bar = 95% CI of mean)", title=f"{m}: effect of each data fix")
    fig.tight_layout()
    save(fig, "07_data_issue_ablation")
    return df


def nested_cv(X_tr, y_tr):
    """Step 3: unbiased comparison of the tuning procedures."""
    outer = RepeatedStratifiedKFold(n_splits=OUTER_FOLDS, n_repeats=2, random_state=SEED + 1)
    inner = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED)
    scores = {}
    for name, (pipe, grid) in get_models().items():
        if name == "Dummy (prior)":
            continue
        t0 = time.time()
        gs = GridSearchCV(pipe, grid, scoring="average_precision", cv=inner, n_jobs=-1)
        cvres = cross_validate(gs, X_tr, y_tr, cv=outer,
                               scoring={"ap": "average_precision", "roc_auc": "roc_auc", "capture20": _capture_scorer})
        scores[name] = {k: cvres[f"test_{k}"] for k in ("ap", "roc_auc", "capture20")}
        print(f"  nested  {name:26s} AP={cvres['test_ap'].mean():.4f} ({time.time()-t0:.0f}s)", flush=True)
    rows = [{"model": n, **{f"{k}_mean": v.mean() for k, v in s.items()},
             **{f"{k}_sd": v.std(ddof=1) for k, v in s.items()}} for n, s in scores.items()]
    pd.DataFrame(rows).sort_values("ap_mean", ascending=False).to_csv(TAB / "nested_cv_results.csv", index=False)
    return scores


def mcnemar_exact(y, pa, pb):
    b = int(((pa == y) & (pb != y)).sum()); c = int(((pa != y) & (pb == y)).sum())
    p = stats.binomtest(min(b, c), b + c, 0.5).pvalue if b + c > 0 else 1.0
    return b, c, float(p)


def bootstrap_ci(y, proba, thr, n=2000):
    rng = np.random.default_rng(SEED)
    y = np.asarray(y); out = {k: [] for k in ("ap", "roc_auc", "capture20", "recall", "precision")}
    for _ in range(n):
        idx = rng.integers(0, len(y), len(y))
        if y[idx].min() == y[idx].max():
            continue
        yy, pp = y[idx], proba[idx]; pred = (pp >= thr).astype(int)
        out["ap"].append(average_precision_score(yy, pp)); out["roc_auc"].append(roc_auc_score(yy, pp))
        out["capture20"].append(capture_at(yy, pp)); out["recall"].append(recall_score(yy, pred))
        out["precision"].append(precision_score(yy, pred, zero_division=0))
    return {k: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] for k, v in out.items()}


def run_experiments(X_tr, X_te, y_tr, y_te, Xd_tr) -> dict:
    style()
    summary = {}

    print("Step 1  grid search (5x3 repeated stratified CV)", flush=True)
    searches, cv_table = tune_all(X_tr, y_tr)
    summary["lr_grid"] = lr_grid_summary(searches)

    print("Step 2  data-issue ablation", flush=True)
    abl = data_issue_ablation(searches, X_tr, y_tr, Xd_tr)
    summary["ablation"] = abl.round(4).to_dict(orient="records")

    print("Step 3  nested CV", flush=True)
    nested = nested_cv(X_tr, y_tr)
    ranked = sorted(nested, key=lambda n: nested[n]["ap"].mean(), reverse=True)
    best_name = ranked[0]
    n_tr_inner = int(len(X_tr) * (OUTER_FOLDS - 1) / OUTER_FOLDS)
    tests = []
    for other in ranked[1:]:
        d, t, p = corrected_ttest(nested[best_name]["ap"], nested[other]["ap"], n_tr_inner, len(X_tr) - n_tr_inner)
        tests.append({"best": best_name, "vs": other, "mean_ap_diff": d, "t": t, "p": p})
    pd.DataFrame(tests).to_csv(TAB / "nested_cv_significance.csv", index=False)
    summary["nested_best"] = best_name
    summary["nested_tests"] = tests
    summary["nested"] = {n: {k: [float(v.mean()), float(v.std(ddof=1))] for k, v in s.items()} for n, s in nested.items()}

    fig, ax = plt.subplots(figsize=(8, 3.6))
    ax.boxplot([nested[n]["ap"] for n in ranked], tick_labels=[SHORT[n] for n in ranked], widths=0.5,
               medianprops=dict(color=PALETTE[1], linewidth=2))
    for i, n in enumerate(ranked, 1):
        ax.scatter(np.full(10, i) + np.random.default_rng(i).uniform(-.1, .1, 10), nested[n]["ap"],
                   s=12, color=PALETTE[0], alpha=0.7, zorder=3)
    ax.axhline(y_tr.mean(), color="#999999", ls="--", lw=1)
    ax.text(len(ranked) + 0.45, y_tr.mean(), "chance", fontsize=7, color="#666666", va="center", ha="right")
    ax.set_ylabel("Outer-fold average precision")
    ax.set_title("Nested cross-validation (outer 5x2, inner 5-fold grid search)")
    save(fig, "08_nested_cv")

    print("Step 4  operating point + Step 5 test evaluation", flush=True)
    final_names = ["Random Forest", "Gradient Boosting (HGB)", "Logistic Regression",
                   "k-Nearest Neighbours", "Decision Tree"]
    test_rows, probas, thrs = [], {}, {}
    for name in ["Dummy (prior)"] + final_names:
        est = searches[name].best_estimator_
        proba = est.predict_proba(X_te)[:, 1]
        probas[name] = proba
        test_rows.append({"model": name, "operating_point": "default 0.5", **metrics_at(y_te, proba)})
        if name == "Dummy (prior)":
            continue
        thr, _ = budget_threshold(est, X_tr, y_tr)
        thrs[name] = thr
        test_rows.append({"model": name, "operating_point": "budget 20% (train OOF)", **metrics_at(y_te, proba, thr)})
    test_df = pd.DataFrame(test_rows)
    test_df.to_csv(TAB / "test_results.csv", index=False)

    final = best_name
    thr = thrs[final]; p_final = probas[final]
    summary["final_model"] = final
    summary["final_threshold"] = thr
    summary["final_test"] = {k: (float(v) if not isinstance(v, str) else v) for k, v in metrics_at(y_te, p_final, thr).items()}
    summary["final_ci"] = bootstrap_ci(y_te, p_final, thr)
    p_lr = probas["Logistic Regression"]
    if final != "Logistic Regression":
        summary["mcnemar_final_vs_lr_budget"] = mcnemar_exact(
            np.asarray(y_te), (p_final >= thr).astype(int), (p_lr >= thrs["Logistic Regression"]).astype(int))
        summary["lr_ci"] = bootstrap_ci(y_te, p_lr, thrs["Logistic Regression"])

    # ROC + PR
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    for c, name in zip(PALETTE, final_names):
        fpr, tpr, _ = roc_curve(y_te, probas[name])
        axes[0].plot(fpr, tpr, color=c, lw=1.8, label=f"{SHORT[name]} (AUC {roc_auc_score(y_te, probas[name]):.3f})")
        pr, rc, _ = precision_recall_curve(y_te, probas[name])
        axes[1].plot(rc, pr, color=c, lw=1.8, label=f"{SHORT[name]} (AP {average_precision_score(y_te, probas[name]):.3f})")
    axes[0].plot([0, 1], [0, 1], color="#999999", ls="--", lw=1)
    axes[0].set(xlabel="False positive rate", ylabel="True positive rate (recall)", title="ROC curves (test set)")
    axes[1].axhline(y_te.mean(), color="#999999", ls="--", lw=1)
    axes[1].set(xlabel="Recall", ylabel="Precision", title="Precision-recall curves (test set)")
    axes[0].legend(fontsize=7, loc="lower right"); axes[1].legend(fontsize=7, loc="upper right")
    save(fig, "09_roc_pr_curves")

    # cumulative gains: the business view of thr pr curve
    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    fr = np.linspace(0, 1, 201)
    for c, name in zip(PALETTE, final_names[:3]):
        ax.plot(fr * 100, [capture_at(y_te, probas[name], f) * 100 if f > 0 else 0 for f in fr], color=c, lw=1.8,
                label=f"{SHORT[name]} (captures {capture_at(y_te, probas[name])*100:.0f}% at 20%)")
    ax.plot([0, 100], [0, 100], color="#999999", ls="--", lw=1, label="random calling")
    ax.axvline(CONTACT_BUDGET * 100, color="#666666", ls=":", lw=1)
    ax.set(xlabel="% of clients called (highest score first)", ylabel="% of all subscribers reached",
           title="Cumulative gains (test set)")
    ax.legend(fontsize=7.5, loc="lower right")
    save(fig, "10_cumulative_gains")

    # confusion matrices: final model, default vs budget threshold
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.4))
    for ax, (t, lab) in zip(axes, [(0.5, "default threshold 0.50"), (thr, f"budget threshold {thr:.2f}")]):
        cm = confusion_matrix(y_te, (p_final >= t).astype(int))
        ax.imshow(cm, cmap="Blues"); ax.grid(False)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=14,
                        color="white" if cm[i, j] > cm.max() / 2 else "#191919")
        ax.set_xticks([0, 1], ["no", "yes"]); ax.set_yticks([0, 1], ["no", "yes"])
        ax.set_xlabel("Predicted"); ax.set_ylabel("Actual"); ax.set_title(f"{SHORT[final]}, {lab}", fontsize=9)
    save(fig, "11_confusion_matrices")

    #calibration
    fig, ax = plt.subplots(figsize=(5, 4.2))
    for c, name in zip(PALETTE, final_names[:3]):
        fy, fx = calibration_curve(y_te, probas[name], n_bins=8, strategy="quantile")
        ax.plot(fx, fy, marker="o", markersize=5, color=c, lw=1.6,
                label=f"{SHORT[name]} (Brier {brier_score_loss(y_te, probas[name]):.3f})")
    ax.plot([0, 1], [0, 1], color="#999999", ls="--", lw=1)
    ax.set(xlabel="Mean predicted probability", ylabel="Observed subscription rate", title="Reliability diagram (test set)")
    ax.legend(fontsize=7)
    save(fig, "12_calibration")
    summary["brier_test"] = {SHORT[n]: float(brier_score_loss(y_te, probas[n])) for n in final_names}

    #learning curves
    second = "Logistic Regression" if final != "Logistic Regression" else "Random Forest"
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.7), sharey=True)
    lc = {}
    for ax, name in zip(axes, [final, second]):
        sizes, trs, vas = learning_curve(searches[name].best_estimator_, X_tr, y_tr,
                                         cv=StratifiedKFold(5, shuffle=True, random_state=SEED),
                                         scoring="average_precision", train_sizes=np.linspace(0.1, 1, 8), n_jobs=-1)
        for c, s, lab in [(PALETTE[0], trs, "training"), (PALETTE[1], vas, "validation")]:
            ax.plot(sizes, s.mean(1), color=c, marker="o", markersize=4, label=lab)
            ax.fill_between(sizes, s.mean(1) - s.std(1), s.mean(1) + s.std(1), color=c, alpha=0.15)
        ax.set(title=f"Learning curve: {SHORT[name]}", xlabel="Training samples"); ax.legend(fontsize=8)
        lc[SHORT[name]] = {"sizes": sizes.tolist(), "train": trs.mean(1).round(4).tolist(), "val": vas.mean(1).round(4).tolist()}
    axes[0].set_ylabel("Average precision")
    save(fig, "13_learning_curves")
    summary["learning_curves"] = lc

    # permutation importance on the 15 raw input columns
    est = searches[final].best_estimator_
    pi_te = permutation_importance(est, X_te, y_te, scoring="average_precision", n_repeats=30, random_state=SEED, n_jobs=-1)
    pi_tr = permutation_importance(est, X_tr, y_tr, scoring="average_precision", n_repeats=10, random_state=SEED, n_jobs=-1)
    imp = pd.DataFrame({"feature": X_tr.columns, "train_mean": pi_tr.importances_mean,
                        "test_mean": pi_te.importances_mean, "test_sd": pi_te.importances_std}
                       ).sort_values("test_mean", ascending=False)
    imp.to_csv(TAB / "permutation_importance.csv", index=False)
    top = imp.iloc[::-1]
    fig, ax = plt.subplots(figsize=(6.5, 4.6))
    ax.barh(top["feature"], top["test_mean"], xerr=top["test_sd"], color=PALETTE[0], height=0.65,
            error_kw=dict(ecolor="#666666", lw=1))
    ax.axvline(0, color="#999999", lw=1)
    ax.set(xlabel="Mean drop in average precision when permuted (30 repeats)",
           title=f"Permutation importance: {SHORT[final]} (test set)")
    save(fig, "14_permutation_importance")
    summary["importance"] = imp[["feature", "train_mean", "test_mean", "test_sd"]].round(4).values.tolist()

    # LR coefficients (interpretable baseline)
    lr = searches["Logistic Regression"].best_estimator_
    names = lr[:-1].get_feature_names_out()
    coefs = pd.Series(lr.named_steps["clf"].coef_[0], index=names).sort_values(key=np.abs, ascending=False)
    coefs.round(4).to_csv(TAB / "lr_coefficients.csv", header=["coef"])
    summary["lr_n_features"] = int(len(coefs)); summary["lr_n_nonzero"] = int((coefs != 0).sum())
    summary["lr_top_coefs"] = coefs.head(8).round(3).to_dict()
    summary["test_n"] = int(len(y_te)); summary["test_pos"] = int(y_te.sum())

    with open(TAB / "summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=str)
    return {"summary": summary, "searches": searches, "probas": probas, "thrs": thrs}
