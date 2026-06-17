"""Gradient boosting + MLflow tracking — Fase 2a.

Quattro run LightGBM con configurazioni distinte, ognuna pensata per testare
una scelta progettuale (capacita', regolarizzazione, gestione classi). Lo stesso
preprocessing della baseline LR (Fase 1c) -> il confronto e' "a parita' di pre"
e attribuisce la differenza al solo modello.

Tutte le metriche e l'artifact della pipeline finiscono in mlruns/ (file store
locale). UI: `mlflow ui` -> http://localhost:5000.
"""
from __future__ import annotations

import sys
import warnings

# NB: `import mlflow` e' LAZY dentro main()/train_one(). threshold.py importa
# WINNING_RUN da questo modulo (training-only) e api.py importa threshold.py:
# se mlflow fosse module-level, l'immagine Docker di serving (che NON lo
# installa, per ridurre la size) crasherebbe al boot con ModuleNotFoundError.

import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import (
    brier_score_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from creditpulse.config import (
    DATA_FILE,
    FEATURE_COLUMNS,
    RANDOM_STATE,
    TARGET_COLUMN,
    TEST_SIZE,
)
from creditpulse.pipeline import build_gbm_pipeline

EXPERIMENT_NAME = "creditpulse"

# Vincitore scelto in Fase 2 (vedi MLflow UI): regularized batte gli altri in
# AUC e Brier. Esportato qui per riuso in threshold.py e explain.py.
WINNING_RUN_NAME = "lgbm-regularized"

# Ogni run varia UN asse rispetto alla baseline: capacita', regolarizzazione,
# class imbalance. Il quarto serve da contro-prova: gestire l'imbalance via
# `is_unbalance` di LightGBM e' analogo a `class_weight='balanced'` per LR e
# ATTESO PEGGIORARE la calibrazione (Brier).
RUNS = [
    {
        "name": "lgbm-baseline",
        "desc": "LightGBM default (200 alberi, lr=0.1, leaves=31)",
        "params": {
            "n_estimators": 200,
            "learning_rate": 0.1,
            "num_leaves": 31,
            "random_state": RANDOM_STATE,
            "n_jobs": -1,
            "verbose": -1,
        },
    },
    {
        "name": "lgbm-more-capacity",
        "desc": "piu' alberi + lr piu' bassa + foglie larghe",
        "params": {
            "n_estimators": 500,
            "learning_rate": 0.05,
            "num_leaves": 63,
            "random_state": RANDOM_STATE,
            "n_jobs": -1,
            "verbose": -1,
        },
    },
    {
        "name": "lgbm-regularized",
        "desc": "min_child_samples=100 + reg_alpha=0.1 (anti-overfit)",
        "params": {
            "n_estimators": 500,
            "learning_rate": 0.05,
            "num_leaves": 31,
            "min_child_samples": 100,
            "reg_alpha": 0.1,
            "random_state": RANDOM_STATE,
            "n_jobs": -1,
            "verbose": -1,
        },
    },
    {
        "name": "lgbm-class-balanced",
        "desc": "is_unbalance=True (attesa: AUC ~uguale, Brier peggio)",
        "params": {
            "n_estimators": 500,
            "learning_rate": 0.05,
            "num_leaves": 31,
            "is_unbalance": True,
            "random_state": RANDOM_STATE,
            "n_jobs": -1,
            "verbose": -1,
        },
    },
]

WINNING_RUN = next(r for r in RUNS if r["name"] == WINNING_RUN_NAME)


def evaluate(pipeline, X_test, y_test) -> dict:
    proba = pipeline.predict_proba(X_test)[:, 1]
    pred = (proba >= 0.5).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y_test, proba)),
        "brier": float(brier_score_loss(y_test, proba)),
        "precision_at_0.5": float(precision_score(y_test, pred, zero_division=0)),
        "recall_at_0.5": float(recall_score(y_test, pred, zero_division=0)),
    }


def train_one(cfg, X_train, X_test, y_train, y_test) -> dict:
    import mlflow
    import mlflow.sklearn

    with mlflow.start_run(run_name=cfg["name"]):
        mlflow.set_tag("description", cfg["desc"])
        mlflow.set_tag("preprocessing", "shared-with-baseline-LR")
        mlflow.set_tag("model_family", "lightgbm")
        mlflow.log_params(cfg["params"])
        mlflow.log_param("test_size", TEST_SIZE)
        mlflow.log_param("random_state", RANDOM_STATE)

        pipeline = build_gbm_pipeline(LGBMClassifier(**cfg["params"]))
        pipeline.fit(X_train, y_train)  # fit su X_train, come la baseline

        metrics = evaluate(pipeline, X_test, y_test)
        mlflow.log_metrics(metrics)

        # Artifact della pipeline (preprocessing + modello, tutto-in-uno).
        # Sara' caricato in api.py al boot e usato per /predict e /explain.
        # serialization_format="cloudpickle": il default di MLflow 3.x e' skops,
        # che e' piu' sicuro ma non riconosce classi custom (SentinelToNaN).
        # Cloudpickle e' lo standard storico sklearn ed e' OK per artifact
        # che produciamo e consumiamo noi end-to-end.
        mlflow.sklearn.log_model(
            pipeline,
            name="pipeline",
            serialization_format="cloudpickle",
        )

        print(
            f"  AUC={metrics['roc_auc']:.4f}  Brier={metrics['brier']:.4f}  "
            f"P@0.5={metrics['precision_at_0.5']:.4f}  "
            f"R@0.5={metrics['recall_at_0.5']:.4f}"
        )
        return {"run": cfg["name"], **metrics}


def main() -> int:
    if not DATA_FILE.exists():
        print(
            f"[err] dataset non trovato: {DATA_FILE}\n  -> 'make data' prima.",
            file=sys.stderr,
        )
        return 1

    import mlflow

    # Silenzia warning di MLflow su naming/inferenze di schema poco rilevanti,
    # e il warning di sklearn su feature names mancanti a predict (cosmetico:
    # X_test passa per la stessa ColumnTransformer di X_train).
    warnings.filterwarnings("ignore", category=UserWarning, module="mlflow")
    warnings.filterwarnings(
        "ignore",
        message="X does not have valid feature names",
        category=UserWarning,
    )

    df = pd.read_csv(DATA_FILE, index_col=0)
    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=TEST_SIZE,
        stratify=y,
        random_state=RANDOM_STATE,
    )
    print(f"[split] train={len(X_train):,}  test={len(X_test):,}")

    mlflow.set_experiment(EXPERIMENT_NAME)

    results = []
    for cfg in RUNS:
        print(f"\n--- run: {cfg['name']} ({cfg['desc']}) ---")
        results.append(train_one(cfg, X_train, X_test, y_train, y_test))

    # Confronto finale + benchmark contro la baseline LR di Fase 1c (AUC 0.8205).
    df_res = pd.DataFrame(results)
    df_res = df_res.sort_values("roc_auc", ascending=False).reset_index(drop=True)
    print("\n--- CONFRONTO (ordinato per AUC) ---")
    print(df_res.to_string(index=False, float_format=lambda x: f"{x:.4f}"))
    print(
        "\nBaseline LR (Fase 1c): AUC=0.8205  Brier=0.1568\n"
        "Tutto cio' che batte questi numeri giustifica il modello piu' complesso.\n"
    )
    print(
        "MLflow UI:\n"
        "  1) nello stesso virtualenv: `mlflow ui` (oppure `make mlflow-ui`)\n"
        "  2) apri http://localhost:5000\n"
        "  3) sezione 'Experiments' -> 'creditpulse' -> confronta i 4 run\n"
        "     (puoi selezionarli tutti e cliccare 'Compare' per la vista parallela)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
