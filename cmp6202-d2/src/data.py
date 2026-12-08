"""Data loading, integrity checks and the stratified train/test split.

Dataset: Bank Marketing, file bank.csv (Moro, Rita and Cortez, 2014; UCI ML
Repository, DOI 10.24432/C5K306, licence CC BY 4.0). 4,521 clients, 16 inputs,
binary target y = subscribed to a term deposit. The file is shipped in data/.
"""
import hashlib

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .config import (CATEGORICAL, DATA, DATA_SHA256, LEAKY, NUMERIC, SEED, TEST_SIZE,
                     UNKNOWN_COLS)


def verify_file() -> bool:
    """True if data/bank.csv is byte-identical to the copy the results were produced with."""
    return hashlib.sha256(DATA.read_bytes()).hexdigest() == DATA_SHA256


def load_raw() -> pd.DataFrame:
    df = pd.read_csv(DATA, sep=";")
    for c in df.columns:                       
        if not pd.api.types.is_numeric_dtype(df[c]):
            df[c] = df[c].astype(object)
    return df


def load_data(keep_duration: bool = False) -> tuple[pd.DataFrame, pd.Series]:
    """Return X and y (1 = subscribed).

    `duration` (call length) is dropped by default: it is only known after the
    call has ended, so a model using it cannot be used to decide whom to call.
    The UCI documentation itself recommends discarding it for realistic models.
    It is kept only for the leakage experiment (keep_duration=True).
    """
    df = load_raw()
    y = (df["y"] == "yes").astype(int).rename("subscribed")
    cols = NUMERIC + CATEGORICAL + ([LEAKY] if keep_duration else [])
    return df[cols].copy(), y


def integrity_report(X: pd.DataFrame, y: pd.Series) -> dict:
    """Data-quality audit reported in Section 2.3 (question E1)."""
    rep = {
        "n_rows": len(X), "n_features": X.shape[1],
        "explicit_missing": int(X.isna().sum().sum()),
        "duplicate_rows": int(pd.concat([X, y], axis=1).duplicated().sum()),
        "unknown_counts": {c: int((X[c] == "unknown").sum()) for c in UNKNOWN_COLS + ["poutcome"]},
        "pdays_sentinel_-1": int((X["pdays"] == -1).sum()),
        "poutcome_unknown_iff_never_contacted": bool(
            ((X["poutcome"] == "unknown") == (X["pdays"] == -1)).all()
            and ((X["pdays"] == -1) == (X["previous"] == 0)).all()),
        "negative_balance": int((X["balance"] < 0).sum()),
        "positive_rate": float(y.mean()),
    }
    cu = X["contact"] == "unknown"
    rep["contact_unknown_in_may_jun"] = float(X.loc[cu, "month"].isin(["may", "jun"]).mean())
    rep["rows_with_any_unknown"] = int((X[UNKNOWN_COLS] == "unknown").any(axis=1).sum())
    return rep


def split(X, y):
    """Stratified 80/20 hold-out. The test set is locked away until Section 4."""
    return train_test_split(X, y, test_size=TEST_SIZE, stratify=y, random_state=SEED)


def iqr_outlier_counts(X: pd.DataFrame) -> pd.Series:
    """Rows outside Tukey fences (Q1-1.5IQR, Q3+1.5IQR) per numeric feature."""
    q1, q3 = X.quantile(0.25), X.quantile(0.75)
    iqr = q3 - q1
    return ((X < q1 - 1.5 * iqr) | (X > q3 + 1.5 * iqr)).sum().sort_values(ascending=False)


def cramers_v(a: pd.Series, b: pd.Series) -> float:
    """Bias-uncorrected Cramer's V from a chi-square contingency table."""
    from scipy.stats import chi2_contingency
    t = pd.crosstab(a, b)
    chi2 = chi2_contingency(t, correction=False)[0]
    return float(np.sqrt(chi2 / (t.values.sum() * (min(t.shape) - 1))))
