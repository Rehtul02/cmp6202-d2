"""Single entry point: reproduces every table and figure in the report.

    python run_all.py            # about 25-35 min on a 2-core laptop

Outputs are written to outputs/figures and outputs/tables.
"""
import os

# silence library warnings in parallel workers too (they inherit the environment)
os.environ.setdefault("PYTHONWARNINGS", "ignore::UserWarning,ignore::FutureWarning,ignore::RuntimeWarning")

import json
import platform
import time
import warnings

import numpy as np
import pandas as pd
import sklearn

from src.config import SEED, TAB
from src.data import load_data, split, verify_file
from src.eda import run_eda
from src.experiments import run_experiments
from src.improvements import run_improvements

warnings.filterwarnings("ignore")


def main():
    np.random.seed(SEED)
    t0 = time.time()
    if not verify_file():
        print("WARNING: data/bank.csv differs from the file the reported results were produced with.")
    X, y = load_data()
    Xd, _ = load_data(keep_duration=True)       # only for the leakage analysis
    X_tr, X_te, y_tr, y_te = split(X, y)
    Xd_tr = Xd.loc[X_tr.index]
    print(f"Train {X_tr.shape}, positive {y_tr.mean():.3f} | Test {X_te.shape}, positive {y_te.mean():.3f}")

    eda = run_eda(X_tr, y_tr, X, y, Xd_tr)
    eda["split"] = {"train": len(X_tr), "test": len(X_te),
                    "train_pos": int(y_tr.sum()), "test_pos": int(y_te.sum())}
    with open(TAB / "eda_findings.json", "w") as f:
        json.dump(eda, f, indent=2, default=str)
    print("EDA complete", flush=True)

    res = run_experiments(X_tr, X_te, y_tr, y_te, Xd_tr)
    print("Step 6  improvements (soft vote, calibration, error analysis)", flush=True)
    imp = run_improvements(res["searches"], res["summary"]["final_model"], X_tr, X_te, y_tr, y_te)
    with open(TAB / "improvements.json", "w") as f:
        json.dump(imp, f, indent=2, default=str)
    env = {"python": platform.python_version(), "scikit-learn": sklearn.__version__,
           "pandas": pd.__version__, "numpy": np.__version__,
           "runtime_minutes": round((time.time() - t0) / 60, 1)}
    with open(TAB / "environment.json", "w") as f:
        json.dump(env, f, indent=2)
    print("Done", env)


if __name__ == "__main__":
    main()
