"""Test endpoint FastAPI — Fase 4b."""
from __future__ import annotations


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json() == {"status": "ok"}


def test_model_info(client):
    r = client.get("/model-info")
    assert r.status_code == 200
    body = r.json()
    # forma minima attesa
    for k in ("model_name", "package_version", "threshold", "metrics", "training"):
        assert k in body, f"manca {k}"
    assert 0 < body["threshold"] < 1
    for k in ("roc_auc", "brier", "expected_cost_at_optimal", "expected_cost_at_0_5"):
        assert k in body["metrics"]
    # Smoke check (env-independent): AUC > 0.5 = meglio del caso.
    # L'assertion stringente (AUC > 0.83 sul dataset reale) e' una verifica
    # MANUALE post-training, non un check di CI: la CI gira su dati sintetici
    # e l'AUC dipende dal dataset, non solo dal codice.
    assert body["metrics"]["roc_auc"] > 0.5


def test_predict_valid(client, base_profile):
    r = client.post("/predict", json=base_profile)
    assert r.status_code == 200, r.text
    body = r.json()
    assert 0.0 <= body["probability_default"] <= 1.0
    assert body["decision"] in {"default", "affidabile"}
    assert body["threshold_used"] > 0


def test_predict_rejects_negative_age(client, base_profile):
    bad = {**base_profile, "age": -1}
    r = client.post("/predict", json=bad)
    assert r.status_code == 422


def test_predict_rejects_missing_required_field(client, base_profile):
    incomplete = {k: v for k, v in base_profile.items() if k != "age"}
    r = client.post("/predict", json=incomplete)
    assert r.status_code == 422


def test_predict_rejects_delinquency_sentinel(client, base_profile):
    # 96 e 98 sono codici 'unknown' del dataset: l'API non deve accettarli
    # come valori validi da un client esterno (vedi schemas.py).
    bad = {**base_profile, "NumberOfTimes90DaysLate": 96}
    r = client.post("/predict", json=bad)
    assert r.status_code == 422


def test_predict_accepts_null_income(client, base_profile):
    # MonthlyIncome puo' essere null (~20% nel dataset originale).
    profile = {**base_profile, "MonthlyIncome": None}
    r = client.post("/predict", json=profile)
    assert r.status_code == 200


def test_explain_shape_and_factors(client, base_profile):
    r = client.post("/explain?top_k=3", json=base_profile)
    assert r.status_code == 200, r.text
    body = r.json()
    assert "factors" in body
    assert len(body["factors"]) == 3
    for f in body["factors"]:
        assert {"feature", "value", "shap_value", "direction"} <= set(f.keys())
        assert f["direction"] in {"increases risk", "reduces risk"}


def test_explain_top_k_bounds(client, base_profile):
    # top_k fuori range -> 422 (vedi Query(ge=1, le=10))
    r = client.post("/explain?top_k=0", json=base_profile)
    assert r.status_code == 422
    r = client.post("/explain?top_k=100", json=base_profile)
    assert r.status_code == 422


def test_predict_and_explain_agree(client, base_profile):
    # /predict e /explain devono ritornare la stessa proba per la stessa istanza.
    p = client.post("/predict", json=base_profile).json()
    e = client.post("/explain", json=base_profile).json()
    assert abs(p["probability_default"] - e["probability_default"]) < 1e-9
    assert p["decision"] == e["decision"]


def test_report_returns_pdf(client, base_profile):
    r = client.post("/report", json=base_profile)
    assert r.status_code == 200, r.text
    # content-type PDF
    assert r.headers["content-type"].startswith("application/pdf")
    # magic bytes del PDF + dimensione plausibile
    assert r.content.startswith(b"%PDF-")
    assert len(r.content) > 2000, "PDF sospettosamente piccolo"
    # download attivo
    assert "attachment" in r.headers.get("content-disposition", "").lower()


def test_report_rejects_invalid_input(client, base_profile):
    bad = {**base_profile, "age": -5}
    r = client.post("/report", json=bad)
    assert r.status_code == 422
