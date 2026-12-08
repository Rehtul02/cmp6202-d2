"""Section 4.4 follow-up experiments, run after the main evaluation.

 A. Soft-voting ensemble of the tuned LR, RF and HGB pipelines: does averaging
    diverse models improve ranking? Evaluated by 5x3 CV on training data first.
 B. Probability calibration (isotonic, CalibratedClassifierCV) of the final model:
    class re-weighting distorts probabilities, which matters if the bank uses
    them as expected-value estimates rather than only for ranking.
 C. Error analysis: which subscribers does the final model miss at the budget
    threshold, and why?
All choices use training data only; the test set is only scored.
"""
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import VotingClassifier
from sklearn.metrics import brier_score_loss
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold, cross_validate

from .config import SEED, TAB
from .experiments import SCORING, budget_threshold, metrics_at


def run_improvements(searches, final, X_tr, X_te, y_tr, y_te) -> dict:
    out, rows = {}, []
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=SEED)
    members = ["Logistic Regression", "Random Forest", "Gradient Boosting (HGB)"]

    # A. soft vote
    vote = VotingClassifier([(n, clone(searches[n].best_estimator_)) for n in members], voting="soft")
    cvr = cross_validate(vote, X_tr, y_tr, scoring=SCORING, cv=cv, n_jobs=-1)
    out["vote_cv"] = {k: [float(cvr[f"test_{k}"].mean()), float(cvr[f"test_{k}"].std())] for k in ("ap", "roc_auc", "capture20")}
    vote.fit(X_tr, y_tr)
    pv = vote.predict_proba(X_te)[:, 1]
    thr_v, _ = budget_threshold(vote, X_tr, y_tr)
    rows.append({"model": "Soft vote (LR+RF+HGB)", "operating_point": "budget 20% (train OOF)", **metrics_at(y_te, pv, thr_v)})
    print(f"  soft vote CV AP={out['vote_cv']['ap'][0]:.4f}", flush=True)

    # B. isotonic calibration of the final model
    base = searches[final].best_estimator_
    cal = CalibratedClassifierCV(clone(base), method="isotonic", cv=StratifiedKFold(5, shuffle=True, random_state=SEED))
    cvc = cross_validate(cal, X_tr, y_tr, scoring=SCORING, cv=cv, n_jobs=-1)
    out["calibrated_cv"] = {k: [float(-cvc[f"test_{k}"].mean() if k == "brier" else cvc[f"test_{k}"].mean())]
                            for k in ("ap", "brier")}
    cal.fit(X_tr, y_tr)
    pc = cal.predict_proba(X_te)[:, 1]
    thr_c, _ = budget_threshold(cal, X_tr, y_tr)
    rows.append({"model": f"{final} + isotonic calibration", "operating_point": "budget 20% (train OOF)",
                 **metrics_at(y_te, pc, thr_c)})
    pb = base.predict_proba(X_te)[:, 1]
    out["brier_before_after"] = [float(brier_score_loss(y_te, pb)), float(brier_score_loss(y_te, pc))]
    out["mean_pred_before_after"] = [float(pb.mean()), float(pc.mean()), float(y_te.mean())]
    pd.DataFrame(rows).to_csv(TAB / "improvement_results.csv", index=False)
    out["rows"] = pd.DataFrame(rows).round(4).to_dict(orient="records")

    # C. error analysis at the budget threshold
    thr, _ = budget_threshold(base, X_tr, y_tr)
    pred = (pb >= thr).astype(int)
    yv = y_te.values
    groups = {"missed subscribers (FN)": (yv == 1) & (pred == 0),
              "found subscribers (TP)": (yv == 1) & (pred == 1),
              "false alarms (FP)": (yv == 0) & (pred == 1)}
    prof = {}
    for g, m in groups.items():
        sub = X_te[m]
        prof[g] = {"n": int(m.sum()),
                   "contact_unknown_%": float((sub.contact == "unknown").mean() * 100),
                   "never_contacted_%": float((sub.pdays == -1).mean() * 100),
                   "poutcome_success_%": float((sub.poutcome == "success").mean() * 100),
                   "month_may_%": float((sub.month == "may").mean() * 100),
                   "housing_loan_%": float((sub.housing == "yes").mean() * 100),
                   "median_balance": float(sub.balance.median()),
                   "median_campaign": float(sub.campaign.median()),
                   "median_score": float(np.median(pb[m]))}
    ea = pd.DataFrame(prof).T
    ea.round(2).to_csv(TAB / "error_analysis.csv")
    out["error_profile"] = ea.round(2).to_dict(orient="index")
    out["threshold"] = thr
    return out
