"""Spiegazione SHAP per singola predizione — Fase 3b.

`TreeExplainer` su LightGBM e' esatto (algoritmo TreeSHAP) e velocissimo:
~ms per istanza. Restituisce contributi al raw log-odds della classe positiva.

Convenzione di segno:
  shap_value > 0  -> la feature SPINGE la proba verso 'default' (rischio)
  shap_value < 0  -> la feature SPINGE verso 'no default' (affidabilita')

L'API e' pensata per essere chiamata da `api.py` (Fase 4): l'explainer si
costruisce UNA VOLTA al boot (vedi `build_tree_explainer`) e si riusa per ogni
richiesta a /explain.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass

import numpy as np
import pandas as pd
import shap
from sklearn.pipeline import Pipeline


@dataclass
class FactorContribution:
    feature: str
    value: float | bool | str
    shap_value: float
    direction: str  # "increases risk" | "reduces risk"

    def __str__(self) -> str:
        sign = "+" if self.shap_value > 0 else "-"
        return (
            f"  {sign} {self.feature:<36} value={str(self.value):>10}  "
            f"shap={self.shap_value:+.4f}  ({self.direction})"
        )


def _humanize(name: str) -> str:
    """Rimuovi i prefissi del ColumnTransformer per ottenere nomi leggibili."""
    if "__missingindicator_" in name:
        return name.split("__missingindicator_", 1)[1] + "_is_missing"
    if "__" in name:
        return name.split("__", 1)[1]
    return name


def build_tree_explainer(pipeline: Pipeline) -> shap.TreeExplainer:
    """Crea il TreeExplainer una volta sola. Usalo per N chiamate a explain_instance."""
    estimator = pipeline.named_steps["clf"]
    return shap.TreeExplainer(estimator)


def explain_instance(
    pipeline: Pipeline,
    instance: pd.DataFrame,
    explainer: shap.TreeExplainer | None = None,
    top_k: int = 5,
) -> list[FactorContribution]:
    """Spiega una singola istanza. `instance` deve essere un DataFrame con UNA riga."""
    if len(instance) != 1:
        raise ValueError(f"instance deve avere 1 riga, ne ha {len(instance)}")

    # Preprocessing identico a quello visto in fit (no fit qui, solo transform).
    preprocessor = pipeline[:-1]
    preprocessed = preprocessor.transform(instance)
    feat_names_out = preprocessor.get_feature_names_out()

    if explainer is None:
        explainer = build_tree_explainer(pipeline)

    raw = explainer.shap_values(preprocessed)
    # Normalizza la forma in (n_features,) per la classe positiva.
    if isinstance(raw, list):
        raw = raw[-1]
    arr = np.asarray(raw)
    if arr.ndim == 3:
        sv = arr[0, :, -1]
    elif arr.ndim == 2:
        sv = arr[0]
    else:
        raise ValueError(f"forma SHAP inattesa: {arr.shape}")

    preprocessed_vec = np.asarray(preprocessed)[0]
    order = np.argsort(-np.abs(sv))[:top_k]

    out: list[FactorContribution] = []
    for idx in order:
        human = _humanize(feat_names_out[idx])
        raw_val = float(preprocessed_vec[idx])
        if human.endswith("_is_missing"):
            display_val: float | bool = bool(round(raw_val))
        else:
            display_val = round(raw_val, 3)
        out.append(
            FactorContribution(
                feature=human,
                value=display_val,
                shap_value=float(sv[idx]),
                direction="increases risk" if sv[idx] > 0 else "reduces risk",
            )
        )
    return out


def main() -> int:
    """Smoke test: addestra il modello vincente e spiega 3 esempi del test set."""
    from lightgbm import LGBMClassifier
    from sklearn.model_selection import train_test_split

    from creditpulse.config import (
        DATA_FILE,
        FEATURE_COLUMNS,
        RANDOM_STATE,
        TARGET_COLUMN,
        TEST_SIZE,
    )
    from creditpulse.pipeline import build_gbm_pipeline
    from creditpulse.train import WINNING_RUN

    if not DATA_FILE.exists():
        print(f"[err] manca {DATA_FILE}", file=sys.stderr)
        return 1

    df = pd.read_csv(DATA_FILE, index_col=0)
    X = df[FEATURE_COLUMNS]
    y = df[TARGET_COLUMN].astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
    )

    print(f"[train] {WINNING_RUN['name']} (per costruire l'explainer)")
    pipeline = build_gbm_pipeline(LGBMClassifier(**WINNING_RUN["params"]))
    pipeline.fit(X_train, y_train)
    explainer = build_tree_explainer(pipeline)

    proba_test = pipeline.predict_proba(X_test)[:, 1]
    idx_low = int(np.argmin(proba_test))
    idx_high = int(np.argmax(proba_test))
    idx_mid = int(np.argsort(np.abs(proba_test - 0.5))[0])

    for label, idx in [
        ("BASSO RISCHIO", idx_low),
        ("ALTO RISCHIO", idx_high),
        ("BORDERLINE (proba ~ 0.5)", idx_mid),
    ]:
        instance = X_test.iloc[[idx]]
        actual = int(y_test.iloc[idx])
        proba = float(proba_test[idx])
        print(f"\n--- {label}  idx={idx}  proba={proba:.4f}  true={actual} ---")
        print("  raw input:")
        for col, val in instance.iloc[0].items():
            print(f"    {col:<40}  {val}")
        print("  top-5 fattori SHAP:")
        for f in explain_instance(pipeline, instance, explainer=explainer, top_k=5):
            print(f)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
