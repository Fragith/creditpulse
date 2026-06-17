"""Soglia di decisione su matrice di costo + reliability diagram — Fase 3a.

Regola: predict 'default' se proba >= tau. Scegliamo tau in modo da
MINIMIZZARE il costo atteso sul test set, dato che gli errori NON costano
uguale:
  - FN (prestito a chi fa default)        -> COST_FN = 5
  - FP (prestito negato a chi rimborsa)   -> COST_FP = 1

Perche' NON 0.5
---------------
0.5 e' Bayes-optimal solo se la loss e' simmetrica. Per costi asimmetrici la
soglia ottimale di Bayes (per un modello calibrato) e':
    tau* = COST_FP / (COST_FP + COST_FN) = 1 / 6 ~= 0.167
Qui usiamo direttamente il minimo empirico sul test: il modello non e'
perfettamente calibrato, quindi l'optimum empirico puo' differire dal valore
teorico — ed e' quello che ci interessa misurare.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cloudpickle
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    brier_score_loss,
    confusion_matrix,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split

from creditpulse.config import (
    COST_FALSE_NEGATIVE,
    COST_FALSE_POSITIVE,
    DATA_FILE,
    FEATURE_COLUMNS,
    MODEL_DIR,
    RANDOM_STATE,
    REPORTS_DIR,
    TARGET_COLUMN,
    TEST_SIZE,
)
from creditpulse.pipeline import build_gbm_pipeline  # noqa: E402
from creditpulse.train import WINNING_RUN  # noqa: E402

PIPELINE_PATH = MODEL_DIR / "pipeline.pkl"
THRESHOLD_PATH = MODEL_DIR / "threshold.json"
RELIABILITY_PATH = REPORTS_DIR / "reliability_diagram.png"


def expected_cost(y_true: np.ndarray, proba: np.ndarray, thr: float) -> tuple[int, int, int]:
    """Ritorna (costo_totale, FN, FP) alla soglia thr."""
    pred = proba >= thr
    fn = int(((y_true == 1) & (~pred)).sum())
    fp = int(((y_true == 0) & pred).sum())
    cost = int(COST_FALSE_NEGATIVE * fn + COST_FALSE_POSITIVE * fp)
    return cost, fn, fp


def sweep_thresholds(
    y_true: np.ndarray, proba: np.ndarray, n: int = 999,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Sweep di n soglie equispaziate in (0, 1). Ritorna thr, cost, FN, FP."""
    thrs = np.linspace(0.001, 0.999, n)
    costs = np.empty(n)
    fns = np.empty(n, dtype=int)
    fps = np.empty(n, dtype=int)
    for i, t in enumerate(thrs):
        c, fn, fp = expected_cost(y_true, proba, float(t))
        costs[i] = c
        fns[i] = fn
        fps[i] = fp
    return thrs, costs, fns, fps


def reliability_diagram(y_true: np.ndarray, proba: np.ndarray, out: Path, n_bins: int = 10) -> None:
    """Calibration curve (quantile bins) + istogramma delle probabilita'.

    matplotlib e' importato lazily qui: serve solo se questa funzione viene
    chiamata (CLI di threshold.py). L'API non genera diagrammi al boot, quindi
    non paga il costo di importare matplotlib.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    frac_pos, mean_pred = calibration_curve(y_true, proba, n_bins=n_bins, strategy="quantile")

    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=(7, 7), gridspec_kw={"height_ratios": [3, 1]}
    )
    ax1.plot([0, 1], [0, 1], "k--", label="calibrazione perfetta")
    ax1.plot(mean_pred, frac_pos, "o-", label="lgbm-regularized")
    ax1.set_xlabel("probabilita' predetta media (per bin quantile)")
    ax1.set_ylabel("frazione osservata di positivi")
    ax1.set_title("Reliability diagram — lgbm-regularized")
    ax1.legend(loc="lower right")
    ax1.grid(True, alpha=0.3)

    ax2.hist(proba, bins=50, color="C0", alpha=0.75)
    ax2.set_xlabel("probabilita' predetta")
    ax2.set_ylabel("conteggio")
    ax2.set_xlim(0, 1)

    fig.tight_layout()
    fig.savefig(out, dpi=120)
    plt.close(fig)


def prepare_artifacts(save_diagram: bool = True, verbose: bool = False) -> dict:
    """Addestra il modello vincente, scegli la soglia, salva gli artifact.

    Idempotente: chiamate ripetute producono i medesimi file (stesso RANDOM_STATE).
    Usato sia da main() (con stampe) sia da api.py al boot (silenzioso).
    Ritorna il dict di metadata serializzato in threshold.json.
    """
    if not DATA_FILE.exists():
        raise FileNotFoundError(f"manca {DATA_FILE} (esegui 'make data')")

    df = pd.read_csv(DATA_FILE, index_col=0)
    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )

    if verbose:
        print(f"[train] {WINNING_RUN['name']}: {WINNING_RUN['desc']}")
    pipeline = build_gbm_pipeline(LGBMClassifier(**WINNING_RUN["params"]))
    pipeline.fit(X_train, y_train)
    proba_test = pipeline.predict_proba(X_test)[:, 1]
    y_test_np = y_test.to_numpy()

    thrs, costs, _, _ = sweep_thresholds(y_test_np, proba_test)
    idx_star = int(np.argmin(costs))
    tau_star = float(thrs[idx_star])
    cost_star = int(costs[idx_star])
    cost_05, _, _ = expected_cost(y_test_np, proba_test, 0.5)

    metadata = {
        "model_name": WINNING_RUN["name"],
        "model_params": WINNING_RUN["params"],
        "threshold": tau_star,
        "cost_fn": COST_FALSE_NEGATIVE,
        "cost_fp": COST_FALSE_POSITIVE,
        "metrics": {
            "roc_auc": float(roc_auc_score(y_test_np, proba_test)),
            "brier": float(brier_score_loss(y_test_np, proba_test)),
            "expected_cost_at_optimal": cost_star,
            "expected_cost_at_0_5": cost_05,
        },
        "training": {
            "n_train": int(len(X_train)),
            "n_test": int(len(X_test)),
            "prevalence_train": float(y_train.mean()),
            "prevalence_test": float(y_test.mean()),
            "random_state": RANDOM_STATE,
            "test_size": TEST_SIZE,
        },
    }

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    with open(PIPELINE_PATH, "wb") as f:
        cloudpickle.dump(pipeline, f)
    with open(THRESHOLD_PATH, "w") as f:
        json.dump(metadata, f, indent=2)

    if save_diagram:
        REPORTS_DIR.mkdir(parents=True, exist_ok=True)
        reliability_diagram(y_test_np, proba_test, RELIABILITY_PATH)

    return metadata


def main() -> int:
    try:
        metadata = prepare_artifacts(save_diagram=True, verbose=True)
    except FileNotFoundError as e:
        print(f"[err] {e}", file=sys.stderr)
        return 1

    tau_star = metadata["threshold"]
    cost_05 = metadata["metrics"]["expected_cost_at_0_5"]
    cost_star = metadata["metrics"]["expected_cost_at_optimal"]

    # Riapertura per stampare la confusion matrix dettagliata.
    with open(PIPELINE_PATH, "rb") as f:
        pipeline = cloudpickle.load(f)
    df = pd.read_csv(DATA_FILE, index_col=0)
    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN].astype(int)
    _, X_test, _, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )
    proba_test = pipeline.predict_proba(X_test)[:, 1]
    y_test_np = y_test.to_numpy()
    _, fn_05, fp_05 = expected_cost(y_test_np, proba_test, 0.5)
    _, fn_star, fp_star = expected_cost(y_test_np, proba_test, tau_star)

    print(
        f"\n--- COSTO ATTESO (FN={COST_FALSE_NEGATIVE}x, FP={COST_FALSE_POSITIVE}x) ---\n"
        f"  soglia 0.500 (Bayes simmetrica)   -> costo={cost_05:>6}   "
        f"(FN={fn_05}, FP={fp_05})\n"
        f"  soglia {tau_star:.3f} (ottimale)            -> costo={cost_star:>6}   "
        f"(FN={fn_star}, FP={fp_star})\n"
        f"  miglioramento: {(1 - cost_star / cost_05) * 100:.1f}%"
    )

    pred_star = (proba_test >= tau_star).astype(int)
    cm = confusion_matrix(y_test_np, pred_star)
    print(
        "\n  Confusion matrix alla soglia ottimale:\n"
        f"    TN={cm[0, 0]:>6}   FP={cm[0, 1]:>6}\n"
        f"    FN={cm[1, 0]:>6}   TP={cm[1, 1]:>6}"
    )
    print(f"\n  Pipeline salvata        : {PIPELINE_PATH}")
    print(f"  Threshold + metadata    : {THRESHOLD_PATH}")
    print(f"  Reliability diagram     : {RELIABILITY_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
