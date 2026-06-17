"""Configurazione centrale di CreditPulse.

Costanti condivise: percorsi, parametri del modello e — punto chiave del progetto —
il rapporto di costo fra errori, usato per scegliere la soglia di decisione.
"""
import os
from pathlib import Path


def _find_root() -> Path:
    """Risali dalla CWD finche' trovi pyproject.toml (= root del progetto).

    In dev (pip install -e .): CWD = repo root -> trovato subito.
    In container (pip install .): WORKDIR = /app, pyproject.toml e' in /app -> /app.
    Override esplicito via env var CREDITPULSE_ROOT.

    Path(__file__).parents[2] NON funziona dopo `pip install .` perche' il
    sorgente finisce in site-packages, lontano dalla cartella dati.
    """
    if env := os.environ.get("CREDITPULSE_ROOT"):
        return Path(env).resolve()
    here = Path.cwd().resolve()
    for p in (here, *here.parents):
        if (p / "pyproject.toml").exists():
            return p
    return here


# --- Percorsi ---
ROOT = _find_root()
DATA_DIR = ROOT / "data" / "raw"
DATA_FILE = DATA_DIR / "cs-training.csv"
MODEL_DIR = ROOT / "models"
REPORTS_DIR = ROOT / "reports"

# --- Matrice di costo (PUNTO DA ASSUNZIONE) ---
# Un falso negativo = prestito concesso a chi farà default: costa molto di più
# di un falso positivo = prestito negato a chi avrebbe ripagato.
# Questo rapporto guida la scelta della soglia in threshold.py (NON 0.5).
COST_FALSE_NEGATIVE = 5.0   # da motivare/tarare in Fase 3
COST_FALSE_POSITIVE = 1.0

# --- Split ---
RANDOM_STATE = 42
TEST_SIZE = 0.2

# --- Schema dataset Give Me Some Credit ---
TARGET_COLUMN = "SeriousDlqin2yrs"

# Gruppi di colonne raggruppati per la strategia di preprocessing applicata
# (vedi pipeline.py e i problemi emersi in notebooks/01_eda.py):
INCOME_COL = "MonthlyIncome"          # ~20% missing -> impute + indicator
AGE_COL = "age"                       # 1 record con age=0 -> sentinel -> NaN -> impute
DELINQ_COLS = [                       # 96/98 sono codici 'unknown' -> NaN -> impute
    "NumberOfTime30-59DaysPastDueNotWorse",
    "NumberOfTime60-89DaysPastDueNotWorse",
    "NumberOfTimes90DaysLate",
]
OTHER_COLS = [                        # nessun NaN noto, ma impute cautelativo
    "RevolvingUtilizationOfUnsecuredLines",
    "DebtRatio",
    "NumberOfOpenCreditLinesAndLoans",
    "NumberRealEstateLoansOrLines",
    "NumberOfDependents",
]
FEATURE_COLUMNS = [INCOME_COL, AGE_COL, *DELINQ_COLS, *OTHER_COLS]

# --- Da popolare in Fase 3 ---
# DECISION_THRESHOLD = ...   # cut-off scelto sulla matrice di costo
