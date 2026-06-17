"""FastAPI service per CreditPulse — Fase 4a.

Endpoint:
  POST /predict     profilo -> probabilita' default + decisione su soglia
  POST /explain     profilo -> probabilita' + top-k fattori SHAP
  GET  /health      liveness
  GET  /model-info  versione, metriche chiave, soglia in uso

Boot
----
La pipeline + l'explainer + la soglia si caricano UNA volta sola al boot
(vedi lifespan). Se gli artifact (models/pipeline.pkl, models/threshold.json)
non esistono, vengono RIGENERATI on-the-fly chiamando
`creditpulse.threshold.prepare_artifacts()`. Questo rende il servizio
auto-bootstrappabile in dev/CI senza richiedere comandi preliminari.

In produzione (Docker, HF Spaces) gli artifact saranno gia' presenti
nell'immagine e il boot sara' quasi istantaneo.
"""
from __future__ import annotations

import json
import logging
from contextlib import asynccontextmanager
from importlib.metadata import version
from typing import Any

import cloudpickle
from fastapi import FastAPI, Query
from fastapi.responses import FileResponse, Response

from creditpulse.config import ROOT
from creditpulse.explain import build_tree_explainer, explain_instance
from creditpulse.report import generate_report
from creditpulse.schemas import (
    ApplicantProfile,
    ExplainResponse,
    FactorOut,
    HealthResponse,
    ModelInfoResponse,
    PredictionResponse,
)
from creditpulse.threshold import PIPELINE_PATH, THRESHOLD_PATH, prepare_artifacts

log = logging.getLogger("creditpulse.api")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s: %(message)s")


class _State:
    """Stato globale caricato al boot. Singleton implicito (modulo-livello)."""
    pipeline: Any = None
    explainer: Any = None
    threshold: float = 0.0
    metadata: dict = {}


_state = _State()


def _decision(proba: float, threshold: float) -> str:
    return "default" if proba >= threshold else "affidabile"


def bootstrap() -> None:
    """Carica pipeline + threshold dagli artifact, rigenerando se mancano.

    Se anche il dataset reale (cs-training.csv di Kaggle) non e' disponibile,
    genera un dataset sintetico di fallback con lo stesso schema. Questo
    permette al container di funzionare:
      - in dev senza Kaggle setup
      - su Hugging Face Spaces dove il CSV non e' versionato (TOS Kaggle)
      - in CI senza credenziali
    Le metriche di /model-info riflettono comunque il training appena fatto.
    """
    from creditpulse.config import DATA_FILE

    if not PIPELINE_PATH.exists() or not THRESHOLD_PATH.exists():
        if not DATA_FILE.exists() or DATA_FILE.stat().st_size < 100_000:
            from creditpulse.synthetic import generate_synthetic_dataset

            log.warning(
                "Dataset reale assente (%s): genero dataset sintetico di fallback.",
                DATA_FILE,
            )
            generate_synthetic_dataset(DATA_FILE)
        log.info("artifact mancanti -> rigenero (prepare_artifacts)...")
        prepare_artifacts(save_diagram=False, verbose=False)
        log.info("artifact rigenerati.")
    with open(PIPELINE_PATH, "rb") as f:
        _state.pipeline = cloudpickle.load(f)
    with open(THRESHOLD_PATH) as f:
        _state.metadata = json.load(f)
    _state.threshold = float(_state.metadata["threshold"])
    _state.explainer = build_tree_explainer(_state.pipeline)
    log.info(
        "boot ok: model=%s  threshold=%.3f  AUC=%.4f  Brier=%.4f",
        _state.metadata["model_name"],
        _state.threshold,
        _state.metadata["metrics"]["roc_auc"],
        _state.metadata["metrics"]["brier"],
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    bootstrap()
    yield
    # Niente da chiudere: pipeline e' in memoria, nessuna risorsa esterna.


app = FastAPI(
    title="CreditPulse",
    description="Credit scoring service — modello LightGBM con soglia su matrice di costo e spiegabilita' SHAP.",
    version=version("creditpulse"),
    lifespan=lifespan,
)


FRONTEND_PATH = ROOT / "frontend" / "index.html"


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    """Serve la single-page application a /. Niente templating: e' HTML statico
    che parla con /predict, /explain, /model-info via fetch."""
    return FileResponse(FRONTEND_PATH, media_type="text/html")


@app.get("/health", response_model=HealthResponse, tags=["meta"])
def health() -> HealthResponse:
    return HealthResponse(status="ok")


@app.get("/model-info", response_model=ModelInfoResponse, tags=["meta"])
def model_info() -> ModelInfoResponse:
    return ModelInfoResponse(
        model_name=_state.metadata["model_name"],
        package_version=version("creditpulse"),
        threshold=_state.threshold,
        cost_fn=_state.metadata["cost_fn"],
        cost_fp=_state.metadata["cost_fp"],
        metrics=_state.metadata["metrics"],
        training=_state.metadata["training"],
    )


@app.post("/predict", response_model=PredictionResponse, tags=["scoring"])
def predict(profile: ApplicantProfile) -> PredictionResponse:
    df = profile.to_dataframe()
    proba = float(_state.pipeline.predict_proba(df)[0, 1])
    return PredictionResponse(
        probability_default=proba,
        decision=_decision(proba, _state.threshold),
        threshold_used=_state.threshold,
    )


@app.post("/explain", response_model=ExplainResponse, tags=["scoring"])
def explain(
    profile: ApplicantProfile,
    top_k: int = Query(default=5, ge=1, le=10),
) -> ExplainResponse:
    df = profile.to_dataframe()
    proba = float(_state.pipeline.predict_proba(df)[0, 1])
    factors = explain_instance(_state.pipeline, df, explainer=_state.explainer, top_k=top_k)
    return ExplainResponse(
        probability_default=proba,
        decision=_decision(proba, _state.threshold),
        threshold_used=_state.threshold,
        factors=[
            FactorOut(
                feature=f.feature,
                value=f.value,
                shap_value=f.shap_value,
                direction=f.direction,
            )
            for f in factors
        ],
    )


@app.post("/report", tags=["scoring"])
def report(profile: ApplicantProfile) -> Response:
    """PDF della valutazione (predizione + SHAP top-5 + nota metodologica)."""
    df = profile.to_dataframe()
    proba = float(_state.pipeline.predict_proba(df)[0, 1])
    decision = _decision(proba, _state.threshold)
    factors = explain_instance(_state.pipeline, df, explainer=_state.explainer, top_k=5)
    pdf_bytes = generate_report(
        profile=profile,
        proba=proba,
        factors=factors,
        threshold=_state.threshold,
        decision=decision,
        metadata=_state.metadata,
    )
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": 'attachment; filename="creditpulse-report.pdf"'},
    )
