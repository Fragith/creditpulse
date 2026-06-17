# CreditPulse — Piano di costruzione

> Servizio ML di credit scoring **deployato end-to-end**.
> Obiettivo portfolio: un modello servito dietro API e raggiungibile a un URL pubblico.

## Contesto per Claude Code

Stiamo costruendo CreditPulse passo passo. **Ogni scelta progettuale deve essere
difendibile in colloquio tecnico** — non implementare i punti chiave come scatole nere.
Dopo ogni fase, spiega "perché questa scelta e non l'alternativa".

I 5 punti che rendono il progetto "da assunzione" (da curare, NON banalizzare):
1. **Deployato e cliccabile** — endpoint vivo a un URL (Hugging Face Spaces).
2. **Costo asimmetrico dell'errore** — soglia scelta su matrice di costo esplicita (FN >> FP), non 0.5.
3. **Probabilità calibrate** — Platt/isotonic + reliability diagram, non solo classi.
4. **Ogni predizione spiegata** — endpoint /explain con top-k fattori SHAP.
5. **Esperimenti tracciati** — MLflow, confronto fra run per giustificare il modello.

## Stack
- Modellazione: scikit-learn (pipeline: preprocessing + gradient boosting; baseline logistic regression)
- Tracking: MLflow
- Spiegabilità: SHAP
- Serving: FastAPI + Pydantic, Uvicorn
- Packaging: Docker multi-stage + docker-compose
- Qualità: pytest + GitHub Actions (lint + test)
- Deploy: Hugging Face Spaces (Docker, porta 7860)
- Frontend: pagina singola HTML/JS (form + score + spiegazione)

## Dataset
Give Me Some Credit. **Mai committare il CSV** (vincolo licenza): scaricato via
`scripts/download_data.py` in `data/raw/` (cartella in .gitignore).

## Struttura del repo
```
creditpulse/
├── src/creditpulse/
│   ├── __init__.py
│   ├── config.py          # costanti: percorsi, matrice di costo, rapporto FN/FP
│   ├── pipeline.py        # preprocessing come pipeline sklearn (no leakage)
│   ├── train_baseline.py  # logistic regression: livello da battere
│   ├── train.py           # gradient boosting + tuning + MLflow + calibrazione
│   ├── threshold.py       # scelta soglia su matrice di costo + reliability diagram
│   ├── explain.py         # SHAP top-k per singola predizione
│   ├── schemas.py         # Pydantic input/output con validazione range
│   └── api.py             # FastAPI: /predict /explain /health /model-info
├── scripts/
│   └── download_data.py   # scarica il dataset (non versionato)
├── notebooks/
│   └── 01_eda.py          # EDA mirata: sbilanciamento, mancanti, outlier
├── tests/
│   ├── test_api.py        # endpoint + input malformato (422)
│   └── test_model.py      # invarianti del modello
├── frontend/
│   └── index.html         # form + visualizzazione score + SHAP
├── data/raw/              # (gitignore) dataset scaricato
├── reports/               # (gitignore) reliability diagram, screenshot
├── models/                # (gitignore) artifact pipeline calibrata
├── .github/workflows/
│   └── ci.yml             # lint + test su push
├── Dockerfile             # multi-stage, immagine snella, porta 7860
├── docker-compose.yml     # sviluppo locale
├── requirements.txt
├── Makefile
├── .gitignore
└── README.md              # architettura, scelte, screenshot MLflow, link live
```

## Fasi (vedi PROMPTS.md per i prompt pronti)
1. Dati & baseline
2. Modello & tracking
3. Soglia & spiegabilità
4. Serving
5. Container & CI
6. Deploy & frontend

## Regole operative
- Commit a fine di OGNI fase (stato pulito a cui tornare).
- Il preprocessing si fitta SOLO sul train (dentro la pipeline) — verificare no leakage.
- L'artifact del modello si carica una volta al boot, non a ogni richiesta.
