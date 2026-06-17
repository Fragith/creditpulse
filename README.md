---
title: CreditPulse
emoji: 📊
colorFrom: green
colorTo: gray
sdk: docker
app_port: 7860
pinned: false
---

# CreditPulse

> ML credit scoring service: probabilita' di default **calibrate**, decisione su **matrice di costo** (FN 5× FP, non 0.5), e ogni predizione **spiegata** con SHAP.
> Tracciato con MLflow, esposto via FastAPI, containerizzato e raggiungibile a un URL pubblico.

🔗 **Live demo:** **[huggingface.co/spaces/fragith/creditpulse](https://huggingface.co/spaces/fragith/creditpulse)** &nbsp;·&nbsp; URL diretto: [fragith-creditpulse.hf.space](https://fragith-creditpulse.hf.space)
📦 **Codice:** [github.com/Fragith/creditpulse](https://github.com/Fragith/creditpulse)

> **Nota sulla demo live.** Lo Space gira su un **dataset sintetico** che rispecchia lo schema di Give Me Some Credit (vedi [`src/creditpulse/synthetic.py`](src/creditpulse/synthetic.py)): il CSV originale di Kaggle non è ridistribuibile per vincolo di licenza, quindi il container al boot genera un dataset equivalente per schema e segnale, e ci addestra sopra. **Le metriche reali (ROC-AUC ≈ 0.865, Brier ≈ 0.049)** si ottengono in locale scaricando il dataset Kaggle e rilanciando il training — sono quelle tracciate su MLflow e documentate qui sotto. La demo serve a verificare end-to-end che API, gauge, SHAP e PDF funzionano; il modello che vedi addestrato sui dati sintetici è strutturalmente identico ma con metriche diverse.

![SCREENSHOT 1 — Frontend: pagina principale a /, con sfondo animato del chart finanziario, gauge circolare con la percentuale di default colorata, badge decisione, threshold rail e tornado SHAP con etichette italiane.](reports/screenshots/01-frontend-result.png)

---

## Cosa fa

Data una scheda richiedente (reddito, eta', esposizione debitoria, ritardi, etc.) il servizio restituisce:

1. **Score calibrato** — probabilita' di default su 12 mesi, allineata alla frequenza osservata (Brier 0.049).
2. **Decisione** — `default` / `affidabile`, su soglia τ = **0.155** scelta minimizzando il costo atteso, non 0.5.
3. **Spiegazione** — top-k fattori SHAP che hanno spinto lo score verso il rischio o verso l'affidabilita'.

## Le scelte che difendo in colloquio

| Decisione | Numeri | Perche' |
|---|---|---|
| **LightGBM contro Logistic Regression** | AUC **0.865** vs 0.820 (+4.5pp), Brier **0.049** vs 0.157 (3× meglio) | Il GBM batte la baseline di un margine non banale e ha calibrazione gia' nativa, prima ancora di Platt/isotonic. Confronto a parita' di preprocessing → la differenza e' solo "modello". |
| **Soglia su matrice di costo (τ = 0.155), non 0.5** | Costo @ 0.5 = 8.411 → costo @ 0.155 = 6.458 (**−23%**) | Un FN (prestito a chi fa default) costa 5× un FP. La regola di Bayes per costi asimmetrici da' τ* = 1/(1+5) ≈ 0.167; l'ottimo empirico (0.155) e' vicinissimo → conferma indiretta che il modello e' calibrato. |
| **No `class_weight="balanced"` sul GBM** | Run a confronto: AUC ~ uguale, Brier **da 0.049 a 0.130** | Riponderare la loss spinge le probabilita' verso 0.5 e rovina la calibrazione. La risposta corretta allo sbilanciamento (~1:14) e' la **soglia di decisione**, non riponderare. |
| **Stessa pipeline di preprocessing per LR e GBM** | imputazione mediana + indicator `income_missing`; sentinelli 96/98 → NaN; `age == 0` → NaN | "Same preprocessing, only the model changes" → il confronto fra modelli e' onesto. |
| **No data leakage** | `pipeline.fit(X_train, y_train)` e' l'**unica** `.fit()` dello script; verifica runtime stampa `imputer.statistics_ == X_train.median()` | Tutto il preprocessing e' dentro `sklearn.Pipeline`. `X_test` viene toccato solo da `predict_proba`. Verificabile leggendo `train_baseline.py:85`. |
| **Soglia non hardcoded ma derivata** | Salvata in `models/threshold.json` con metadata (cost matrix, metriche) | Cambiare la matrice di costo (es. caso fraud → FN 20× FP) significa rigenerare l'artifact, niente magic number nel codice. |
| **Boot del servizio idempotente** | `bootstrap()` carica `pipeline.pkl`; se manca lo **rigenera** chiamando `prepare_artifacts()` | Demo "out of the box": basta avere il dataset in `data/raw/`. Funziona in dev e in container. |
| **Dipendenze separate per training/serving** | `requirements-serve.txt` = 9 pacchetti; niente `mlflow`/`pytest`/`ruff` | Immagine Docker piu' snella; lazy-import di `mlflow` e `matplotlib` per non rompere il path serving. |

## Architettura

```
                    ┌──────────────────────────────────────────────────────────┐
                    │                  CreditPulse (one process)               │
                    │                                                          │
client (browser)    │  ┌─────────────────────────────────────────────────┐     │
   │                │  │  FastAPI app (uvicorn :7860)                    │     │
   │  GET  /        │  │                                                 │     │
   ├───────────────▶│  │  /            -> frontend/index.html (static)   │     │
   │  HTML page     │  │  /predict     -> proba + decisione              │     │
   │                │  │  /explain     -> proba + SHAP top-k             │     │
   │  POST /explain │  │  /health      -> liveness                       │     │
   ├───────────────▶│  │  /model-info  -> metriche, soglia, package ver  │     │
   │  JSON          │  └────────────────────────┬────────────────────────┘     │
   │                │                           │ Pydantic v2 (alias)          │
   │                │                           ▼                              │
   │                │  ┌─────────────────────────────────────────────────┐     │
   │                │  │  Stato caricato al boot (lifespan):             │     │
   │                │  │    • pipeline = ColumnTransformer + LightGBM    │     │
   │                │  │    • threshold = 0.155 (da threshold.json)      │     │
   │                │  │    • explainer = shap.TreeExplainer(lgbm)       │     │
   │                │  └─────────────────────────────────────────────────┘     │
   │                │                           ▲                              │
   │                │                           │ cloudpickle.load             │
   │                │                           │                              │
   │                │  ┌────────────────────────┴────────────────────────┐     │
   │                │  │  models/pipeline.pkl     models/threshold.json  │     │
   │                │  │  (rigenerati al boot se mancano)                │     │
   │                │  └─────────────────────────────────────────────────┘     │
   └────────────────┴──────────────────────────────────────────────────────────┘
                                                ▲
                                                │ training (offline)
                                                │
                  ┌─────────────────────────────┴─────────────────────────────┐
                  │  python -m creditpulse.threshold                          │
                  │    1. carica data/raw/cs-training.csv                     │
                  │    2. split stratificato 80/20  (RANDOM_STATE=42)         │
                  │    3. fit pipeline (lgbm-regularized, vincente Fase 2)    │
                  │    4. sweep soglie → τ minimizza FN*5 + FP*1              │
                  │    5. salva pipeline.pkl, threshold.json,                 │
                  │       reports/reliability_diagram.png                     │
                  └───────────────────────────────────────────────────────────┘
                                                ▲
                                                │ esperimenti
                                                │
                  ┌─────────────────────────────┴─────────────────────────────┐
                  │  python -m creditpulse.train   →  mlruns/  (MLflow store) │
                  │  4 run LightGBM (capacita', regolarizzazione, balance),   │
                  │  ognuna logga params + metriche + artifact pipeline.      │
                  └───────────────────────────────────────────────────────────┘
```

## API

| Metodo | Endpoint | Cosa fa |
|---|---|---|
| GET  | `/`            | single-page UI (HTML) |
| POST | `/predict`     | profilo → `{probability_default, decision, threshold_used}` |
| POST | `/explain?top_k=5` | come `/predict` + lista `factors` (feature, value, shap_value, direction) |
| POST | `/report`      | come `/explain` ma restituisce un **PDF** scaricabile (profilo + esito + SHAP + nota metodologica) |
| GET  | `/health`      | liveness — `{"status":"ok"}` |
| GET  | `/model-info`  | nome modello, package version, soglia, costi, metriche, info training |
| GET  | `/docs`        | Swagger UI auto-generata da FastAPI |

![SCREENSHOT 2 — Swagger UI a /docs: tutti gli endpoint elencati con "Try it out" attivo su /predict o /explain, mostrando lo schema Pydantic del request body con gli alias del dataset GMC.](reports/screenshots/02-swagger-docs.png)

![SCREENSHOT 3 — PDF report: una pagina del PDF generato da /report aperto in un viewer, con intestazione CreditPulse, tabella profilo, percentuale grande colorata, decisione, tabella SHAP e nota metodologica.](reports/screenshots/03-pdf-report.png)

Schema di input (`POST /predict`, `/explain`, `/report`) — JSON con i nomi colonna del dataset GMC:
```json
{
  "MonthlyIncome": 5000,
  "age": 40,
  "NumberOfTime30-59DaysPastDueNotWorse": 0,
  "NumberOfTime60-89DaysPastDueNotWorse": 0,
  "NumberOfTimes90DaysLate": 0,
  "RevolvingUtilizationOfUnsecuredLines": 0.30,
  "DebtRatio": 0.25,
  "NumberOfOpenCreditLinesAndLoans": 8,
  "NumberRealEstateLoansOrLines": 1,
  "NumberOfDependents": 2
}
```
Validazione Pydantic: `age ∈ [18, 110]`, ritardi `∈ [0, 90]` (i sentinelli 96/98 del dataset sono **rifiutati** come input — il preprocessing li gestisce nel training, non nell'API contract).

## Come girare in locale

### Opzione 1 — venv (sviluppo, hot-reload)

```bash
# 1. crea venv 3.12 + installa deps + package editable
python -m venv .venv
source .venv/bin/activate            # Linux/Mac
.venv/Scripts/activate.bat           # Windows
pip install -r requirements.txt
pip install -e .

# 2. scarica il dataset (Kaggle API: una tantum, vedi sotto "Setup dataset")
make data

# 3. (opzionale) addestra il modello vincente + sweep soglia + reliability diagram
python -m creditpulse.threshold

# 4. avvia l'API (Swagger su /docs, frontend su /)
make api
# oppure: uvicorn creditpulse.api:app --port 7860 --reload
```

Apri http://127.0.0.1:7860 → vedi il frontend, clicca **Valuta rischio**.

### Opzione 2 — Docker (riproducibile, identico a produzione)

```bash
docker build -t creditpulse .
docker run -d -p 7860:7860 --name creditpulse creditpulse
# attendi ~12s al primo boot (il container fa training su 120k righe)
curl http://127.0.0.1:7860/health
```

Oppure con compose (`models/` viene montato, il pipeline.pkl persiste fra restart):
```bash
docker compose up --build
```

### Setup dataset (Kaggle)

Il dataset **Give Me Some Credit** non e' versionato (TOS Kaggle vieta la redistribuzione). Per scaricarlo:

1. `pip install kaggle`
2. Crea un token API su https://www.kaggle.com/settings/account → **Create New Token**, salva `kaggle.json` in `~/.kaggle/` (Linux/Mac) o `%USERPROFILE%\.kaggle\` (Windows)
3. Accetta una tantum le regole della competition: https://www.kaggle.com/c/GiveMeSomeCredit/rules
4. `make data` → scarica `cs-training.csv` in `data/raw/`

Alternativa senza credenziali: `CREDITPULSE_DATA_URL=<url> make data` (mirror diretto a CSV o ZIP).

## Test e CI

```bash
pytest -q    # 14 test, ~3s sul dataset reale
```

- `tests/test_api.py` (10): endpoint, validazione input (422 su `age=-1`, sentinel 96, campo mancante), parita' tra `/predict` e `/explain`.
- `tests/test_model.py` (4): invarianti del modello (piu' ritardi/debito ⇒ proba non inferiore), determinismo, range probabilita'.
- `tests/conftest.py`: se manca il dataset (es. CI senza Kaggle), **sintetizza** un CSV compatibile con segnale realistico → la pipeline e gli endpoint sono testabili anche in GitHub Actions.

CI: GitHub Actions (`.github/workflows/ci.yml`) gira ruff + pytest su Python 3.12 ad ogni push e PR.

## MLflow

Il training (`make train`) lancia 4 run LightGBM e logga tutto su un file store locale (`mlruns/`).

```bash
make mlflow-ui   # http://127.0.0.1:5000
```

![SCREENSHOT 4 — MLflow UI: vista "Compare" con i 4 run LightGBM affiancati (parametri + metriche), che mostra come lgbm-regularized vinca su AUC e Brier e is_unbalance crolli sul Brier.](reports/screenshots/04-mlflow-compare.png)

Il vincitore (`lgbm-regularized`) viene scelto sulla base del confronto AUC + Brier. Le altre tre run servono come **prove negative** che chiudono altrettanti dibattiti (piu' capacita' non aiuta, `is_unbalance` rovina la calibrazione, ecc.).

## Stack

scikit-learn 1.9 · LightGBM 4.6 · SHAP 0.52 · FastAPI 0.137 + Pydantic v2 · MLflow 3.14 · Docker multi-stage · pytest 9 + ruff · GitHub Actions · Hugging Face Spaces (Docker, porta 7860).

## Struttura del repo

```
creditpulse/
├── src/creditpulse/
│   ├── config.py          # path, matrice di costo, schema colonne
│   ├── pipeline.py        # ColumnTransformer + SentinelToNaN
│   ├── train_baseline.py  # LR + verify_no_leakage()
│   ├── train.py           # 4 run LightGBM + MLflow (mlflow lazy-imported)
│   ├── threshold.py       # sweep costo + reliability diagram + prepare_artifacts()
│   ├── explain.py         # SHAP TreeExplainer + naming pulito
│   ├── schemas.py         # Pydantic input/output con alias dataset GMC
│   └── api.py             # FastAPI: /, /predict, /explain, /health, /model-info
├── frontend/index.html    # SPA single-file (HTML + CSS + JS vanilla)
├── tests/                 # test_api, test_model, conftest con synth fallback
├── notebooks/01_eda.py    # EDA mirata: sbilanciamento, mancanti, sentinelli 96/98
├── scripts/download_data.py
├── Dockerfile             # multi-stage, libgomp1, user non-root uid=1000
├── docker-compose.yml
├── requirements.txt       # training-full
├── requirements-serve.txt # solo runtime
├── pyproject.toml
└── .github/workflows/ci.yml
```

---

_Progetto di portfolio. Francesco Puggioni._
