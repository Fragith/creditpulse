"""Preprocessing pipeline scikit-learn — Fase 1c.

Gestisce i problemi emersi dall'EDA (notebooks/01_eda.py):
  * MonthlyIncome ~20% missing    -> median impute + indicator binario `income_missing`
  * age == 0 (1 record)           -> sentinel -> NaN -> median impute
  * Delinquency 96/98 (~269 righe) -> sentinel -> NaN -> median impute
  * altre colonne                  -> median impute (cautelativo)

NO LEAKAGE BY CONSTRUCTION
--------------------------
Tutti gli step sono `BaseEstimator` sklearn: si fittano SOLO quando si chiama
`pipeline.fit(X_train, y_train)`. In `train_baseline.py` quella e' l'unica
chiamata a `.fit()` e riceve solo X_train -> nessuna statistica del test puo'
finire nel preprocessing. Vedi verify_no_leakage() per la dimostrazione runtime.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

from creditpulse.config import AGE_COL, DELINQ_COLS, INCOME_COL, OTHER_COLS


class SentinelToNaN(BaseEstimator, TransformerMixin):
    """Sostituisce valori sentinella con NaN. Stateless: non impara nulla dal fit.

    Esempi nel GMC:
      * `age == 0`       -> errore di dato
      * `delinq == 96/98` -> codici 'unknown' del dataset, non frequenze reali
    Senza questa sostituzione l'imputer non li riconoscerebbe come missing.
    """

    def __init__(self, sentinels):
        self.sentinels = sentinels

    def fit(self, X, y=None):
        # Cattura i nomi colonne per get_feature_names_out
        # (necessario perche' SHAP/ColumnTransformer ne hanno bisogno a valle).
        if hasattr(X, "columns"):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        return self

    def transform(self, X):
        if isinstance(X, pd.DataFrame):
            return X.replace(list(self.sentinels), np.nan)
        X = np.asarray(X, dtype=float).copy()
        for s in self.sentinels:
            X[X == s] = np.nan
        return X

    def get_feature_names_out(self, input_features=None):
        # Pass-through: questo transformer non aggiunge ne' rimuove colonne.
        if input_features is not None:
            return np.asarray(input_features, dtype=object)
        return np.asarray(getattr(self, "feature_names_in_", []), dtype=object)


def build_preprocessor() -> ColumnTransformer:
    """Preprocessing model-agnostic: imputazione + indicator. Nessuno scaling qui."""
    income_pipe = Pipeline(steps=[
        # add_indicator=True aggiunge una colonna binaria "income_missing" in coda.
        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
    ])
    age_pipe = Pipeline(steps=[
        ("zero_to_nan", SentinelToNaN([0])),
        ("impute", SimpleImputer(strategy="median")),
    ])
    delinq_pipe = Pipeline(steps=[
        ("sentinel_to_nan", SentinelToNaN([96, 98])),
        ("impute", SimpleImputer(strategy="median")),
    ])
    other_pipe = Pipeline(steps=[
        ("impute", SimpleImputer(strategy="median")),
    ])
    return ColumnTransformer(
        transformers=[
            ("income", income_pipe, [INCOME_COL]),
            ("age", age_pipe, [AGE_COL]),
            ("delinq", delinq_pipe, DELINQ_COLS),
            ("other", other_pipe, OTHER_COLS),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )


def build_baseline_pipeline(estimator) -> Pipeline:
    """Preprocessor + RobustScaler + estimator (per LR e altri modelli lineari).

    RobustScaler usa mediana e IQR: tollera il long-tail di MonthlyIncome
    (max nell'ordine dei milioni) molto meglio di StandardScaler, senza
    bisogno di un log-transform che obbligherebbe a una scelta arbitraria.
    """
    return Pipeline(steps=[
        ("preprocess", build_preprocessor()),
        ("scale", RobustScaler()),
        ("clf", estimator),
    ])


def build_gbm_pipeline(estimator) -> Pipeline:
    """Preprocessor + estimator (per gradient boosting). NESSUNO SCALER.

    Gli alberi sono invarianti a trasformazioni monotone delle feature:
    scaling/log-transform non cambiano gli split. Stesso preprocessing della
    baseline LR -> il confronto attribuisce la differenza al SOLO modello,
    non a preprocessing diversi.
    """
    return Pipeline(steps=[
        ("preprocess", build_preprocessor()),
        ("clf", estimator),
    ])
