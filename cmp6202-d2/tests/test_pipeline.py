"""Sanity tests: run with `python -m pytest -q` (takes a few seconds)."""
import numpy as np

from src.data import load_data, split, verify_file
from src.experiments import capture_at
from src.models import make_pipe
from src.preprocessing import BankCleaner
from sklearn.linear_model import LogisticRegression


def test_dataset_matches_uci_documentation():
    X, y = load_data()
    assert verify_file()
    assert X.shape == (4521, 15)              # 16 inputs minus the leaky 'duration'
    assert "duration" not in X.columns
    assert int(y.sum()) == 521                # 'yes' = positive class
    assert X.isna().sum().sum() == 0          # missingness is disguised as 'unknown' / -1


def test_split_is_stratified_and_disjoint():
    X, y = load_data()
    X_tr, X_te, y_tr, y_te = split(X, y)
    assert len(X_tr) == 3616 and len(X_te) == 905
    assert set(X_tr.index).isdisjoint(X_te.index)
    assert abs(y_tr.mean() - y_te.mean()) < 0.005


def test_cleaner_recodes_sentinels_and_unknowns():
    X, _ = load_data()
    out = BankCleaner(unknown="impute", fix_sentinels=True).fit_transform(X)
    assert out["pdays"].isna().sum() == (X["pdays"] == -1).sum()
    assert out["contact"].isna().sum() == (X["contact"] == "unknown").sum()
    assert "unknown" not in set(out["poutcome"])
    kept = BankCleaner(unknown="category", fix_sentinels=False).fit_transform(X)
    assert kept.equals(X)


def test_pipeline_has_no_nan_and_handles_unseen_levels():
    X, y = load_data()
    X_tr, X_te, y_tr, _ = split(X, y)
    pipe = make_pipe(LogisticRegression(max_iter=2000), unknown="impute").fit(X_tr, y_tr)
    Z = pipe[:-1].transform(X_te)
    assert np.isfinite(Z).all()
    odd = X_te.head(3).copy(); odd["job"] = "astronaut"      # level never seen in training
    assert pipe.predict_proba(odd).shape == (3, 2)


def test_capture_at_budget():
    y = np.array([1, 0, 0, 0, 1, 0, 0, 0, 0, 0])
    s = np.array([.9, .8, .1, .1, .2, .1, .1, .1, .1, .1])
    assert capture_at(y, s, 0.2) == 0.5       # top 2 of 10 holds 1 of 2 positives
