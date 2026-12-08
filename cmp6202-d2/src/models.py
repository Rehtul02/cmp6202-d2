"""Model zoo: each candidate is a Pipeline (cleaner -> ColumnTransformer -> classifier)
plus a hyperparameter grid.

Design choices
- The data-issue fixes (how 'unknown' is handled, Yeo-Johnson on skewed numerics,
  scaler) are grid parameters for the linear model, so they are tuned, not assumed.
- Tree ensembles are invariant to monotonic transforms and scaling, so those
  slots are fixed to 'passthrough' to save compute.
- class_weight='balanced' is offered wherever supported to test whether the
  11.5% positive rate warrants re-weighting.
"""
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from .config import SEED
from .preprocessing import YEO_JOHNSON, BankCleaner, make_preprocessor


def make_pipe(clf, scale=True, unknown="category", fix_sentinels=True, extra_numeric=()):
    return Pipeline([
        ("clean", BankCleaner(unknown=unknown, fix_sentinels=fix_sentinels)),
        ("prep", make_preprocessor(scale=scale, extra_numeric=extra_numeric)),
        ("clf", clf),
    ])


UNKNOWN_OPTS = ["category", "impute"]
POWER_OPTS = ["passthrough", YEO_JOHNSON]


def get_models() -> dict:
    """Return {name: (pipeline, param_grid)}."""
    return {
        "Dummy (prior)": (make_pipe(DummyClassifier(strategy="prior")), {}),
        "Logistic Regression": (
            make_pipe(LogisticRegression(solver="liblinear", max_iter=5000, random_state=SEED)),
            {
                "clean__unknown": UNKNOWN_OPTS,
                "prep__num__power": POWER_OPTS,
                "prep__num__scale": [StandardScaler(), RobustScaler()],
                "clf__C": [0.01, 0.1, 1, 10],
                "clf__l1_ratio": [0.0, 1.0],        # 0 = L2 (ridge), 1 = L1 (lasso)
                "clf__class_weight": [None, "balanced"],
            },
        ),
        "k-Nearest Neighbours": (
            make_pipe(KNeighborsClassifier()),
            {
                "prep__num__power": POWER_OPTS,
                "clf__n_neighbors": [15, 31, 51, 101],
                "clf__weights": ["uniform", "distance"],
            },
        ),
        "Decision Tree": (
            make_pipe(DecisionTreeClassifier(random_state=SEED), scale=False),
            {
                "clf__max_depth": [3, 5, 8, None],
                "clf__min_samples_leaf": [5, 20, 50],
                "clf__class_weight": [None, "balanced"],
            },
        ),
        "Random Forest": (
            make_pipe(RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=1), scale=False),
            {
                "clf__max_depth": [None, 10],
                "clf__max_features": ["sqrt", 0.3],
                "clf__min_samples_leaf": [1, 5],
                "clf__class_weight": [None, "balanced_subsample"],
            },
        ),
        "Gradient Boosting (HGB)": (
            make_pipe(HistGradientBoostingClassifier(max_iter=200, random_state=SEED), scale=False),
            {
                "clf__learning_rate": [0.03, 0.1],
                "clf__max_depth": [3, None],
                "clf__l2_regularization": [0.0, 1.0],
                "clf__class_weight": [None, "balanced"],
            },
        ),
    }
