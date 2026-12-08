# CMP6202 D2 – Predicting term-deposit subscription before the call (Bank Marketing)

Reproducible supervised-learning study on the UCI **Bank Marketing** dataset, file `bank.csv`
(Moro, Rita and Cortez, 2014; UCI ML Repository, DOI 10.24432/C5K306, licence **CC BY 4.0**).
4,521 clients, 16 input variables, binary target `y` (subscribed to a term deposit; 521 yes = 11.5%).

## Reproduce

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python -m pytest -q          # 5 sanity tests, ~2 s
python run_all.py            # every table and figure
```

All randomness is controlled by `SEED = 42` in `src/config.py`. No internet access is needed.

## Dataset provenance

- `data/bank.csv` is the UCI file `bank.csv` (10% random sample of `bank-full.csv`), semicolon-separated,
  as distributed in `bank.zip` at https://archive.ics.uci.edu/dataset/222/bank+marketing.
- Licence: Creative Commons Attribution 4.0 International (CC BY 4.0). Attribution: Moro, S., Rita, P. and
  Cortez, P. (2014) *Bank Marketing* [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C5K306.
- `tests/test_pipeline.py` checks the SHA-256 recorded in `src/config.py`. 
## Data issues found and how they are handled

| Issue (EDA question) | Evidence (training set) | Fix (all fitted inside CV folds) |
|---|---|---|
| Target leakage: `duration` (E5) | call length is known only after the call; rank-biserial 0.64 | dropped; leak quantified in `07_data_issue_ablation` |
| Disguised missing values (E1) | `unknown` in job 0.8%, education 4.1%, contact 29% | `BankCleaner(unknown=…)`: keep as category **or** impute mode + indicator (tuned) |
| Missing-not-at-random (E1) | 96% of `contact=unknown` rows are May–June | kept as information (category / indicator), not deleted |
| Sentinel values (E1) | `pdays=-1` and `poutcome=unknown` both mean "never contacted" (81.5%) | `pdays` → NaN + indicator; `poutcome` → `not_contacted` |
| Class imbalance (E2) | 11.5% positive | PR-AUC for selection, `class_weight` tuned, budget threshold |
| Skew / outliers (E3) | `balance` skew 4.7 with negative values; `campaign` skew 4.9 | Yeo-Johnson (tuned), RobustScaler (tuned), trees |
| Categorical inputs | 9 nominal columns | `OneHotEncoder(handle_unknown="ignore")` in a `ColumnTransformer` |

## Layout

| Path | Purpose | Report section |
|---|---|---|
| `data/bank.csv` | the dataset (CC BY 4.0) | 1.2 |
| `src/config.py` | seeds, paths, split ratio, CV settings, column lists, palette | all |
| `src/data.py` | load, drop leaky `duration`, integrity audit, stratified split, Cramér's V | 1.2, 2.2, 2.3 |
| `src/eda.py` | EDA questions E1–E5, figures 01–06, association tests | 2.3 |
| `src/preprocessing.py` | `BankCleaner` + `ColumnTransformer` (imputation, Yeo-Johnson, scaling, one-hot) | 2.3, 3.3 |
| `src/models.py` | 6 pipelines + hyperparameter grids | 3.1, 3.3 |
| `src/experiments.py` | grid search, data-issue ablation, nested CV, corrected t-test, budget threshold, test evaluation, bootstrap CIs, McNemar, gains/calibration/learning curves, permutation importance | 3–4 |
| `src/improvements.py` | soft-voting ensemble, isotonic calibration, error analysis | 4.4 |
| `run_all.py` | single entry point | – |
| `tests/test_pipeline.py` | data/split/cleaner/pipeline tests | – |
| `outputs/figures/`, `outputs/tables/` | figures and CSV/JSON results; `summary.json` holds the headline numbers | – |

## Leakage safeguards

1. `duration` is removed before modelling; it is used only to measure the leak.
2. The test set is split off before EDA statistics and is scored once per final model.
3. Cleaning, imputation, encoding, power transform and scaling are pipeline steps refitted in every CV fold.
4. The decision threshold (top 20% of clients) is set from out-of-fold training predictions.
5. The final model is chosen by nested CV, not by test score.

## Tutorials and documentation used

scikit-learn User Guide: *Column transformer with mixed types*; *Imputation of missing values*;
*Pipelines and composite estimators*; *Nested versus non-nested cross-validation*; *Probability calibration*;
*Permutation feature importance*. CMP6202 lecture notes, Weeks 2–7 and 10.
