"""Baseline LogisticRegression — Fase 1c.

Scopo: livello minimo difensibile da battere con il gradient boosting in Fase 2.
Non puntiamo alla performance massima: vogliamo un baseline interpretabile e una
PROVA che la pipeline NON ha data leakage.
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    brier_score_loss,
    confusion_matrix,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from creditpulse.config import (
    DATA_FILE,
    FEATURE_COLUMNS,
    INCOME_COL,
    RANDOM_STATE,
    TARGET_COLUMN,
    TEST_SIZE,
)
from creditpulse.pipeline import build_baseline_pipeline


def verify_no_leakage(pipeline, X_train: pd.DataFrame, X_test: pd.DataFrame) -> None:
    """Prova runtime che l'imputer ha visto SOLO X_train.

    Estraiamo `SimpleImputer.statistics_` dall'income-pipe e lo confrontiamo
    con la mediana di X_train (atteso) e di X_test (NON atteso).
    """
    preprocess = pipeline.named_steps["preprocess"]
    income_imputer = preprocess.named_transformers_["income"].named_steps["impute"]
    learned = float(income_imputer.statistics_[0])

    train_median = float(X_train[INCOME_COL].median())
    test_median = float(X_test[INCOME_COL].median())

    print("\n--- NO-LEAKAGE CHECK (su MonthlyIncome) ---")
    print("  Punto di fit:  pipeline.fit(X_train, y_train)  <-- unica chiamata in tutto lo script")
    print(f"  imputer.statistics_[0]    = {learned:>10,.2f}")
    print(f"  X_train['MonthlyIncome']  = {train_median:>10,.2f}  <-- deve coincidere")
    print(f"  X_test ['MonthlyIncome']  = {test_median:>10,.2f}  <-- mai usato in fit")
    if not np.isclose(learned, train_median):
        print("  [ATTENZIONE] discrepanza: possibile leakage o riordino righe.")
        return
    if np.isclose(train_median, test_median):
        # Su 150k righe le due mediane possono coincidere per caso: il check
        # strutturale (codice) e' comunque conclusivo, ma lo segnaliamo.
        print("  OK strutturale: l'imputer ha statistiche == X_train.median().")
        print("       (nota: in questo caso train e test hanno mediana uguale per caso)")
    else:
        print("  OK: la statistica appresa coincide con il train, NON col test.")


def main() -> int:
    if not DATA_FILE.exists():
        print(
            f"[err] dataset non trovato: {DATA_FILE}\n  -> esegui 'make data' prima.",
            file=sys.stderr,
        )
        return 1

    df = pd.read_csv(DATA_FILE, index_col=0)
    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        stratify=y,           # 1:14 -> stratificare e' obbligatorio
        random_state=RANDOM_STATE,
    )
    print(
        f"[split] train={len(X_train):,}  test={len(X_test):,}  "
        f"prevalenza train={y_train.mean() * 100:.2f}%  "
        f"test={y_test.mean() * 100:.2f}%"
    )

    pipeline = build_baseline_pipeline(
        LogisticRegression(
            class_weight="balanced",   # compensa lo sbilanciamento ~1:14
            max_iter=2000,
            random_state=RANDOM_STATE,
        )
    )

    # ================================================================
    # UNICA CHIAMATA A .fit() DELL'INTERO SCRIPT.
    # Tutto il preprocessing (sentinella->NaN, median impute, indicator,
    # RobustScaler) viene fittato esclusivamente su X_train.
    # X_test non e' mai stato passato a nessun .fit*() della pipeline.
    # ================================================================
    pipeline.fit(X_train, y_train)
    verify_no_leakage(pipeline, X_train, X_test)

    # --- Valutazione su test ---
    proba_test = pipeline.predict_proba(X_test)[:, 1]
    pred_test = (proba_test >= 0.5).astype(int)

    auc = roc_auc_score(y_test, proba_test)
    brier = brier_score_loss(y_test, proba_test)
    prec = precision_score(y_test, pred_test, zero_division=0)
    rec = recall_score(y_test, pred_test, zero_division=0)
    cm = confusion_matrix(y_test, pred_test)

    print("\n--- BASELINE: LogisticRegression(class_weight='balanced') ---")
    print(f"  ROC-AUC        : {auc:.4f}")
    print(f"  Brier score    : {brier:.4f}    (piu' basso = meglio calibrato)")
    print(f"  Precision@0.5  : {prec:.4f}")
    print(f"  Recall@0.5     : {rec:.4f}")
    print("  Confusion matrix (rows=true, cols=pred):")
    print(f"    TN={cm[0, 0]:>6}   FP={cm[0, 1]:>6}")
    print(f"    FN={cm[1, 0]:>6}   TP={cm[1, 1]:>6}")
    print(
        "\nNota: 0.5 e' una soglia provvisoria. In Fase 3 la sceglieremo sulla\n"
        "matrice di costo (FN = 5x FP) e non sara' 0.5."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
