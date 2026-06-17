"""Generazione PDF della valutazione — Fase 6 extra.

Layout pensato come pratica di fido interna:
  - intestazione minimal con brand e timestamp
  - profilo richiedente in tabella due colonne
  - esito con probabilità grande e decisione
  - tabella SHAP top-k con direzione
  - nota metodologica (3 righe difendibili)
  - footer con metriche modello

ReportLab Platypus: niente coordinate manuali, il flusso si adatta automaticamente
all'altezza pagina. Helvetica + Courier (built-in, niente font da embeddare).
"""
from __future__ import annotations

from datetime import datetime
from io import BytesIO

from reportlab.lib import colors
from reportlab.lib.enums import TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    HRFlowable,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from creditpulse.explain import FactorContribution
from creditpulse.schemas import ApplicantProfile

# Etichette italiane (stesse del frontend).
FEATURE_LABELS_IT: dict[str, str] = {
    "MonthlyIncome": "Reddito mensile",
    "age": "Età",
    "NumberOfTime30-59DaysPastDueNotWorse": "Ritardi 30-59 giorni",
    "NumberOfTime60-89DaysPastDueNotWorse": "Ritardi 60-89 giorni",
    "NumberOfTimes90DaysLate": "Ritardi 90+ giorni",
    "RevolvingUtilizationOfUnsecuredLines": "Utilizzo credito",
    "DebtRatio": "Debito/reddito",
    "NumberOfOpenCreditLinesAndLoans": "Linee di credito",
    "NumberRealEstateLoansOrLines": "Mutui immobiliari",
    "NumberOfDependents": "Persone a carico",
}

FIELD_UNITS: dict[str, str] = {
    "MonthlyIncome": "EUR",
    "age": "anni",
}

# Colori (allineati al frontend ma desaturati per stampa).
GREEN_HEX = "#10B981"
RED_HEX = "#EF4444"
DARK_HEX = "#1A1A1A"
GRAY_HEX = "#737373"
LIGHT_GRAY_HEX = "#E5E5E5"

GREEN = colors.HexColor(GREEN_HEX)
RED = colors.HexColor(RED_HEX)
DARK = colors.HexColor(DARK_HEX)
GRAY = colors.HexColor(GRAY_HEX)
LIGHT_GRAY = colors.HexColor(LIGHT_GRAY_HEX)


def _humanize(name: str) -> str:
    if name.endswith("_is_missing"):
        base = name.replace("_is_missing", "")
        return f"{FEATURE_LABELS_IT.get(base, base)} (mancante)"
    return FEATURE_LABELS_IT.get(name, name)


def _format_value(value) -> str:
    """Italian-style: virgola decimale, punto migliaia."""
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "sì" if value else "no"
    if isinstance(value, int):
        return f"{value:,}".replace(",", ".")
    if isinstance(value, float):
        if value.is_integer() and abs(value) < 1_000_000:
            return f"{int(value):,}".replace(",", ".")
        return f"{value:.2f}".replace(".", ",")
    return str(value)


def _format_shap(v: float) -> str:
    sign = "+" if v > 0 else ""
    return f"{sign}{v:.3f}".replace(".", ",")


def _build_styles() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()["Normal"]
    return {
        "brand":     ParagraphStyle("brand",   parent=base, fontName="Helvetica-Bold",
                                    fontSize=12, textColor=DARK,  leading=14),
        "tagline":   ParagraphStyle("tagline", parent=base, fontName="Helvetica",
                                    fontSize=9, textColor=GRAY, leading=11),
        "meta":      ParagraphStyle("meta",    parent=base, fontName="Helvetica",
                                    fontSize=9, textColor=GRAY, leading=11, alignment=TA_RIGHT),
        "eyebrow":   ParagraphStyle("eyebrow", parent=base, fontName="Helvetica-Bold",
                                    fontSize=7.5, textColor=GREEN, leading=10),
        "body":      ParagraphStyle("body",    parent=base, fontName="Helvetica",
                                    fontSize=10, textColor=DARK, leading=14),
        "body_sm":   ParagraphStyle("body_sm", parent=base, fontName="Helvetica",
                                    fontSize=9, textColor=GRAY, leading=12.5),
        "outcome_n": ParagraphStyle("outcome", parent=base, fontName="Helvetica-Bold",
                                    fontSize=36, leading=40, alignment=TA_LEFT),
        "decision":  ParagraphStyle("decision",parent=base, fontName="Helvetica-Bold",
                                    fontSize=12, leading=15),
    }


def generate_report(
    profile: ApplicantProfile,
    proba: float,
    factors: list[FactorContribution],
    threshold: float,
    decision: str,
    metadata: dict,
) -> bytes:
    """Restituisce i bytes del PDF di valutazione."""
    buf = BytesIO()
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=18 * mm, rightMargin=18 * mm,
        topMargin=18 * mm, bottomMargin=18 * mm,
        title="CreditPulse — Report di valutazione",
        author="CreditPulse",
    )
    S = _build_styles()
    is_risk = decision == "default"
    deciding_color = RED if is_risk else GREEN
    deciding_hex = RED_HEX if is_risk else GREEN_HEX
    decision_label = "ALTO RISCHIO" if is_risk else "AFFIDABILE"

    story = []

    # ----- Intestazione -----
    now_str = datetime.now().strftime("%d/%m/%Y, %H:%M")
    head = Table(
        [[
            Paragraph("CreditPulse", S["brand"]),
            Paragraph(f"Generato il {now_str}", S["meta"]),
        ]],
        colWidths=[doc.width * 0.5, doc.width * 0.5],
    )
    head.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 0),
        ("RIGHTPADDING", (0, 0), (-1, -1), 0),
        ("TOPPADDING", (0, 0), (-1, -1), 0),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
    ]))
    story.append(head)
    story.append(Paragraph("Report di valutazione del rischio di credito", S["tagline"]))
    story.append(Spacer(1, 10))
    story.append(HRFlowable(width="100%", thickness=0.8, color=GREEN))
    story.append(Spacer(1, 18))

    # ----- Profilo -----
    story.append(Paragraph("PROFILO DEL RICHIEDENTE", S["eyebrow"]))
    story.append(Spacer(1, 6))

    profile_dict = profile.model_dump(by_alias=True)
    rows = []
    for col in [
        "MonthlyIncome", "age",
        "NumberOfTime30-59DaysPastDueNotWorse",
        "NumberOfTime60-89DaysPastDueNotWorse",
        "NumberOfTimes90DaysLate",
        "RevolvingUtilizationOfUnsecuredLines",
        "DebtRatio",
        "NumberOfOpenCreditLinesAndLoans",
        "NumberRealEstateLoansOrLines",
        "NumberOfDependents",
    ]:
        label = _humanize(col)
        unit = FIELD_UNITS.get(col)
        value = profile_dict.get(col)
        text = _format_value(value)
        if unit and value is not None:
            text = f"{text} {unit}"
        rows.append([label, text])

    t = Table(rows, colWidths=[doc.width * 0.6, doc.width * 0.4])
    t.setStyle(TableStyle([
        ("FONTNAME", (0, 0), (0, -1), "Helvetica"),
        ("FONTSIZE", (0, 0), (-1, -1), 10),
        ("TEXTCOLOR", (0, 0), (-1, -1), DARK),
        ("FONTNAME", (1, 0), (1, -1), "Courier"),
        ("ALIGN", (1, 0), (1, -1), "RIGHT"),
        ("LINEBELOW", (0, 0), (-1, -1), 0.35, LIGHT_GRAY),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("LEFTPADDING", (0, 0), (-1, -1), 0),
        ("RIGHTPADDING", (0, 0), (-1, -1), 0),
    ]))
    story.append(t)
    story.append(Spacer(1, 22))

    # ----- Esito -----
    story.append(Paragraph("ESITO DELLA VALUTAZIONE", S["eyebrow"]))
    story.append(Spacer(1, 6))

    pct = proba * 100
    pct_text = f"{pct:.2f}".replace(".", ",")
    proba_para = Paragraph(
        f"<font color='{deciding_hex}'>{pct_text}%</font>",
        S["outcome_n"],
    )
    decision_para = Paragraph(
        f"<font color='{deciding_hex}'>{decision_label}</font><br/>"
        f"<font color='{GRAY_HEX}' size='9'>"
        f"Soglia di decisione: {threshold:.3f}<br/>"
        f"(matrice di costo FN = {metadata['cost_fn']:.0f}× FP = {metadata['cost_fp']:.0f}×)"
        f"</font>",
        S["decision"],
    )
    outcome = Table(
        [[proba_para, decision_para]],
        colWidths=[doc.width * 0.45, doc.width * 0.55],
    )
    outcome.setStyle(TableStyle([
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 0),
        ("RIGHTPADDING", (0, 0), (-1, -1), 0),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    story.append(outcome)
    story.append(Paragraph(
        "<font size='9' color='" + GRAY_HEX + "'>probabilità di default su 12 mesi</font>",
        S["body_sm"],
    ))
    story.append(Spacer(1, 22))

    # ----- Fattori SHAP -----
    story.append(Paragraph("FATTORI DETERMINANTI (SHAP)", S["eyebrow"]))
    story.append(Spacer(1, 6))

    factor_rows = [["Fattore", "Valore", "Contributo", "Direzione"]]
    for f in factors:
        factor_rows.append([
            _humanize(f.feature),
            _format_value(f.value),
            _format_shap(f.shap_value),
            "Aumenta rischio" if f.shap_value > 0 else "Riduce rischio",
        ])

    ft = Table(
        factor_rows,
        colWidths=[doc.width * 0.38, doc.width * 0.15, doc.width * 0.17, doc.width * 0.30],
    )
    ft_styles = [
        # header
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, 0), 8),
        ("TEXTCOLOR", (0, 0), (-1, 0), GRAY),
        ("LINEBELOW", (0, 0), (-1, 0), 0.6, LIGHT_GRAY),
        # body
        ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 1), (-1, -1), 10),
        ("TEXTCOLOR", (0, 1), (0, -1), DARK),
        ("FONTNAME", (1, 1), (2, -1), "Courier"),
        ("ALIGN", (1, 1), (2, -1), "RIGHT"),
        ("LINEBELOW", (0, 1), (-1, -1), 0.3, LIGHT_GRAY),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("LEFTPADDING", (0, 0), (-1, -1), 0),
        ("RIGHTPADDING", (0, 0), (-1, -1), 0),
    ]
    # Colore semantico per shap e direzione
    for i, f in enumerate(factors, start=1):
        c = RED if f.shap_value > 0 else GREEN
        ft_styles.append(("TEXTCOLOR", (2, i), (2, i), c))
        ft_styles.append(("TEXTCOLOR", (3, i), (3, i), c))
    ft.setStyle(TableStyle(ft_styles))
    story.append(ft)
    story.append(Spacer(1, 22))

    # ----- Nota metodologica -----
    story.append(Paragraph("NOTA METODOLOGICA", S["eyebrow"]))
    story.append(Spacer(1, 6))
    auc = metadata["metrics"]["roc_auc"]
    brier = metadata["metrics"]["brier"]
    note = (
        f"Il modello è un gradient boosting (LightGBM) addestrato sul dataset Give Me Some Credit. "
        f"Le probabilità di default sono calibrate (Brier score di test = {brier:.4f}, "
        f"ROC-AUC = {auc:.4f}). "
        f"La soglia di decisione di {threshold:.3f} <b>non è 0,5</b>: è quella che minimizza il costo "
        f"atteso sul test set, data una matrice di costo asimmetrica in cui un falso negativo "
        f"(prestito a chi farà default) costa cinque volte un falso positivo "
        f"(prestito negato a chi avrebbe rimborsato). "
        f"I fattori determinanti sono calcolati con SHAP (TreeExplainer): ogni valore rappresenta "
        f"il contributo della feature al log-odds della classe positiva. Lo score è prodotto da un "
        f"modello statistico, non sostituisce la valutazione di un analista."
    )
    story.append(Paragraph(note, S["body_sm"]))
    story.append(Spacer(1, 16))

    # ----- Footer -----
    story.append(HRFlowable(width="100%", thickness=0.4, color=LIGHT_GRAY))
    story.append(Spacer(1, 6))
    n_test = metadata["training"]["n_test"]
    prevalence = metadata["training"]["prevalence_test"] * 100
    footer_html = (
        f"<font size='8' color='{GRAY_HEX}'>"
        f"Modello: <font name='Courier'>{metadata['model_name']}</font> &nbsp;·&nbsp; "
        f"ROC-AUC: {auc:.4f} &nbsp;·&nbsp; "
        f"Brier: {brier:.4f} &nbsp;·&nbsp; "
        f"Test set: {n_test:,} casi &nbsp;·&nbsp; "
        f"Prevalenza: {prevalence:.2f}%"
        f"</font>"
    )
    story.append(Paragraph(footer_html, S["body_sm"]))

    doc.build(story)
    return buf.getvalue()
