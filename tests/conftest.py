"""Fixture condivise per i test API + invarianti del modello."""
from __future__ import annotations

import pytest


@pytest.fixture(scope="session", autouse=True)
def ensure_dataset():
    """Garantisce che il dataset esista. Se non c'e' (CI), lo sintetizza.

    Inoltre, se erano stati salvati artifact da un'esecuzione precedente con
    dataset reale, li rimuoviamo per evitare confusione fra dataset reale e
    sintetico nello stesso run.
    """
    from creditpulse.config import DATA_FILE, MODEL_DIR
    from creditpulse.synthetic import generate_synthetic_dataset
    from creditpulse.threshold import PIPELINE_PATH, THRESHOLD_PATH

    if not DATA_FILE.exists() or DATA_FILE.stat().st_size < 100_000:
        generate_synthetic_dataset(DATA_FILE)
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
