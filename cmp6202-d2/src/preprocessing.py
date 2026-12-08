"""Data-cleaning transformer and the ColumnTransformer used by every model.

Every step sits inside a Pipeline, so imputation statistics, encoder levels,
power-transform parameters and scaling are re-fitted on each training fold and
never see validation or test rows. The data-issue fixes are hyperparameters, so
cross-validation decides empirically whether each one helps.
"""
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, PowerTransformer, StandardScaler

from .config import CATEGORICAL, NUMERIC, UNKNOWN_COLS


class BankCleaner(BaseEstimator, TransformerMixin):
    """Fix the disguised-missing and sentinel values found in EDA (stateless).

    unknown : 'category' keeps 'unknown' in job/education/contact as its own level;
              'impute' turns it into NaN so the downstream imputer fills it and adds a
              missing-indicator column.
    fix_sentinels : if True,
        - poutcome 'unknown' -> 'not_contacted' (EDA: it occurs if and only if the
          client was never contacted before, so it is structural, not missing);
        - pdays -1 -> NaN (-1 means 'never contacted'; as a number it would sit
          next to 'contacted 1 day ago'). The numeric imputer's indicator column
          then encodes 'never contacted'.
    """

    def __init__(self, unknown: str = "category", fix_sentinels: bool = True):
        self.unknown = unknown
        self.fix_sentinels = fix_sentinels

    def fit(self, X, y=None):
        self.n_features_in_ = X.shape[1]
        self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X):
        X = X.copy()
        if self.unknown == "impute":
            for c in UNKNOWN_COLS:
                X[c] = X[c].astype(object).where(X[c] != "unknown", np.nan)
        if self.fix_sentinels:
            X["poutcome"] = X["poutcome"].replace("unknown", "not_contacted")
            X["pdays"] = X["pdays"].astype(float).where(X["pdays"] != -1, np.nan)
        return X

    def get_feature_names_out(self, input_features=None):
        return self.feature_names_in_


def make_preprocessor(scale: bool = True, extra_numeric=()) -> ColumnTransformer:
    num = Pipeline([
        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
        ("power", "passthrough"),            # tuned: Yeo-Johnson handles negative balances
        ("scale", StandardScaler() if scale else "passthrough"),
    ])
    cat = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent", add_indicator=True)),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer([("num", num, NUMERIC + list(extra_numeric)),
                              ("cat", cat, CATEGORICAL)], verbose_feature_names_out=False)


YEO_JOHNSON = PowerTransformer(method="yeo-johnson", standardize=False)
