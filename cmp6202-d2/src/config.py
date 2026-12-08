"""Central configuration: every random seed, path and split ratio lives here so
that a single change propagates through the whole pipeline (reproducibility)."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "bank.csv"
OUT = ROOT / "outputs"
FIG = OUT / "figures"
TAB = OUT / "tables"
for p in (FIG, TAB):
    p.mkdir(parents=True, exist_ok=True)

DATA_SHA256 = "dc8d576e9bda0f41ee891251bd84bab9a39ce576cba715aac08adc2374a01fde"

SEED = 42            
TEST_SIZE = 0.20     # 80/20 stratified hold-out
CV_FOLDS = 5         
CV_REPEATS = 3       # repeats -> 15 resamples per configuration
OUTER_FOLDS = 5      
CONTACT_BUDGET = 0.20  

NUMERIC = ["age", "balance", "day", "campaign", "pdays", "previous"]
CATEGORICAL = ["job", "marital", "education", "default", "housing", "loan",
               "contact", "month", "poutcome"]
UNKNOWN_COLS = ["job", "education", "contact"]   
LEAKY = "duration"                               # only known after the call ends

# Plot palette
PALETTE = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]
CLASS_COLORS = {"no": "#257de0", "yes": "#f47230"}
TEXT = "#191919"
GRID = "#e5e5e5"
