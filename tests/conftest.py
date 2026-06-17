"""Fixture condivise per i test API + invarianti del modello."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest


def _generate_synthetic_dataset(target: Path, n: int = 2000) -> None:
    """Genera un CSV compatibile con lo schema GMC quando il dataset reale
    non e' disponibile (es. CI senza credenziali Kaggle).

    Il target dipende da delinquencies + utilizzo credito + eta', cosi' il
    modello impara qualcosa di significativo e gli invarianti hanno senso.
    """
    rng = np.random.default_rng(42)

    income = rng.lognormal(8.5, 0.7, n)
    age = rng.integers(20, 85, n)
    late_30 = rng.poisson(0.3, n).clip(max=8)
    late_60 = rng.poisson(0.15, n).clip(max=6)
    late_90 = rng.poisson(0.1, n).clip(max=6)
    util = rng.beta(2, 5, n)
    debt = rng.beta(2, 4, n) * 2
    open_lines = rng.integers(0, 30, n)
    re_lines = rng.integers(0, 5, n)
    deps = rng.integers(0, 8, n)

    risk = (
        late_90 * 0.8
        + late_60 * 0.5
        + late_30 * 0.2
        + util * 0.6
        + debt * 0.1
        - age * 0.005
    )
    target_arr = (rng.uniform(0, 1, n) < 1 / (1 + np.exp(-(risk - 1.2)))).astype(int)

    income_arr = np.where(rng.uniform(0, 1, n) < 0.2, np.nan, income)
    deps_arr = np.where(rng.uniform(0, 1, n) < 0.03, np.nan, deps.astype(float))

    df = pd.DataFrame(
        {
            "SeriousDlqin2yrs": target_arr,
            "RevolvingUtilizationOfUnsecuredLines": util,
            "age": age,
            "NumberOfTime30-59DaysPastDueNotWorse": late_30,
            "DebtRatio": debt,
            "MonthlyIncome": income_arr,
            "NumberOfOpenCreditLinesAndLoans": open_lines,
            "NumberOfTimes90DaysLate": late_90,
            "NumberRealEstateLoansOrLines": re_lines,
            "NumberOfTime60-89DaysPastDueNotWorse": late_60,
            "NumberOfDependents": deps_arr,
        }
    )
    df.index = np.arange(1, n + 1)
    df.index.name = ""
    target.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(target)


@pytest.fixture(scope="session", autouse=True)
def ensure_dataset():
    """Garantisce che il dataset esista. Se non c'e' (CI), lo sintetizza.

    Inoltre, se erano stati salvati artifact da un'esecuzione precedente con
    dataset reale, li rimuoviamo per evitare confusione fra dataset reale e
    sintetico nello stesso run.
    """
    from creditpulse.config import DATA_FILE, MODEL_DIR
    from creditpulse.threshold import PIPELINE_PATH, THRESHOLD_PATH

    if not DATA_FILE.exists() or DATA_FILE.stat().st_size < 100_000:
        _generate_synthetic_dataset(DATA_FILE)
        # Se ci sono artifact stantii (fatti su dataset reale prima), via.
        for p in (PIPELINE_PATH, THRESHOLD_PATH):
            if p.exists():
                p.unlink()
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
    yield


@pytest.fixture(scope="session")
def base_profile() -> dict:
    """Profilo valido di partenza, in chiavi alias (= nomi del dataset)."""
    return {
        "MonthlyIncome": 5000.0,
        "age": 40,
        "NumberOfTime30-59DaysPastDueNotWorse": 0,
        "NumberOfTime60-89DaysPastDueNotWorse": 0,
        "NumberOfTimes90DaysLate": 0,
        "RevolvingUtilizationOfUnsecuredLines": 0.3,
        "DebtRatio": 0.25,
        "NumberOfOpenCreditLinesAndLoans": 8,
        "NumberRealEstateLoansOrLines": 1,
        "NumberOfDependents": 2,
    }


@pytest.fixture(scope="session")
def client():
    """TestClient FastAPI con lifespan (carica/rigenera artifact al primo uso)."""
    from fastapi.testclient import TestClient

    from creditpulse.api import app

    with TestClient(app) as c:
        yield c


@pytest.fixture(scope="session")
def pipeline(client):
    """Pipeline sklearn caricata dallo stesso stato dell'app."""
    from creditpulse.api import _state
    return _state.pipeline
