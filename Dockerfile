# syntax=docker/dockerfile:1.7
# Multi-stage build per CreditPulse — porta 7860 (compatibile Hugging Face Spaces).
#
# Stage 1 (builder): installa le dipendenze runtime in un prefix isolato.
# Stage 2 (final):   solo Python + dipendenze + codice + dataset. Niente toolchain.
#
# Boot: la prima richiesta innesca prepare_artifacts() (training + soglia)
# perche' pipeline.pkl/threshold.json NON sono nell'immagine. Il dataset CSV
# SI: il container fa training in ~3-5s al primo avvio, poi serve in <1s.

# =============================================================================
FROM python:3.12-slim AS builder
# =============================================================================
WORKDIR /build

# gcc serve a wheel di shap/scipy se non c'e' wheel manylinux per la nostra arch.
# Su python:3.12-slim amd64 le wheel ci sono quasi sempre, ma teniamo gcc
# per sicurezza. Rimosso dall'immagine finale.
RUN apt-get update \
    && apt-get install -y --no-install-recommends gcc \
    && rm -rf /var/lib/apt/lists/*

COPY requirements-serve.txt .
RUN pip install --no-cache-dir --prefix=/install -r requirements-serve.txt

# =============================================================================
FROM python:3.12-slim AS final
# =============================================================================
WORKDIR /app

# libgomp1 = OpenMP runtime, runtime-dep di LightGBM (e di sklearn parallelo).
# Lo slim non lo include di default -> ImportError 'libgomp.so.1'.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

# Copia il prefix Python (site-packages + scripts) dal builder.
COPY --from=builder /install /usr/local

# Codice + frontend + metadata di build.
# Niente COPY del dataset: cs-training.csv (Kaggle) NON e' nel repo per vincolo
# TOS. Al boot, api.py rileva il CSV mancante e lo SOSTITUISCE con un dataset
# sintetico equivalente (creditpulse.synthetic.generate_synthetic_dataset).
# Questo rende l'immagine deployabile su Hugging Face Spaces (build da Git
# senza credenziali Kaggle) senza modifiche.
COPY pyproject.toml ./
COPY src ./src
COPY frontend ./frontend

# Registra `creditpulse` come package importabile (deps gia' installate).
RUN pip install --no-cache-dir --no-deps .

# Utente non-root con uid=1000 (richiesto da HF Spaces).
RUN useradd --create-home --uid 1000 app && chown -R app:app /app
USER app

EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:7860/health').close()" || exit 1

CMD ["python", "-m", "uvicorn", "creditpulse.api:app", "--host", "0.0.0.0", "--port", "7860"]
